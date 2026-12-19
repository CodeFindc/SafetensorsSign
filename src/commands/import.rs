use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::cli::{CheckArgs, FilterArgs, ImportArgs};
use crate::commands::{check, verify};
use crate::error::{AppError, AppResult};
use crate::fs_util::{
    available_space_bytes, checked_buffer_bytes, checked_max_header_bytes,
    compute_import_peak_space, create_new_temp_file, human_bytes, move_file_with_fallback,
    same_filesystem, sync_parent_dir,
};
use crate::hashing::{constant_time_eq_hex, copy_and_hash, hash_file, HashAlgo};
use crate::manifest::{load_manifest, load_patch_manifest, ManifestFile};
use crate::paths::{
    collect_files, paths_overlap, posix_to_fs_path, sidecar_exclude_set, PathMatcher,
};
use crate::progress::{default_jobs, TransferProgress};
use crate::safetensors::{inspect_safetensors_file, is_safetensors_file};
use crate::signing::{checksum_sidecar_path, signature_sidecar_path};

#[derive(Debug, Clone)]
struct ImportItem {
    rel_path: String,
    expected_size: Option<u64>,
    expected_hash: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImportAction {
    Add,
    Replace,
    Skip,
}

struct PlannedImport {
    item: ImportItem,
    action: ImportAction,
    src_path: PathBuf,
    dst_path: PathBuf,
    src_size: u64,
    old_size: Option<u64>,
}

pub fn run(args: ImportArgs, quiet: bool) -> AppResult<()> {
    let buf_size = checked_buffer_bytes(args.io.buffer_mb)?;
    let max_header = checked_max_header_bytes(args.io.max_header_mb)?;

    if !args.patch.exists() || !args.patch.is_dir() {
        return Err(AppError::cli(format!(
            "补丁目录不存在或不是目录: {}",
            args.patch.display()
        )));
    }
    if args.target.exists() && !args.target.is_dir() {
        return Err(AppError::cli(format!(
            "目标路径不是目录: {}",
            args.target.display()
        )));
    }
    if paths_overlap(&args.patch, &args.target) {
        return Err(AppError::cli(format!(
            "补丁目录与目标目录不能相同或相互嵌套: patch={}, target={}",
            args.patch.display(),
            args.target.display()
        )));
    }
    if let Some(bdir) = &args.backup_dir {
        if paths_overlap(&args.target, bdir) || paths_overlap(&args.patch, bdir) {
            return Err(AppError::cli(format!(
                "备份目录不能与目标目录或补丁目录相同或相互嵌套: backup_dir={}",
                bdir.display()
            )));
        }
    }

    let has_trust_flag = args.trust.verify_key.is_some()
        || args.trust.require_sig
        || args.trust.require_self_checksum;

    let manifest_loaded = match &args.manifest {
        Some(mp) => Some(load_manifest(
            mp,
            args.trust.verify_key.as_deref(),
            args.trust.require_self_checksum,
            args.trust.require_sig,
        )?),
        None => None,
    };

    let explicit_patch_manifest = args.patch_manifest.is_some();
    let patch_manifest_path = args
        .patch_manifest
        .clone()
        .unwrap_or_else(|| args.patch.join("patch-manifest.json"));

    if explicit_patch_manifest && !patch_manifest_path.exists() {
        return Err(AppError::cli(format!(
            "指定的补丁清单不存在: {}",
            patch_manifest_path.display()
        )));
    }

    let (algo, items): (HashAlgo, Vec<ImportItem>) = if patch_manifest_path.exists() {
        let patch = load_patch_manifest(
            &patch_manifest_path,
            args.trust.verify_key.as_deref(),
            args.trust.require_self_checksum,
            args.trust.require_sig,
        )?;

        if let Some((manifest, _)) = &manifest_loaded {
            if manifest.algorithm != patch.algorithm {
                return Err(AppError::trust(format!(
                    "哈希算法不匹配: 补丁包为 {}, 主清单为 {}",
                    patch.algorithm, manifest.algorithm
                )));
            }
            if let Some(base_id) = &patch.base_manifest_id {
                if base_id != &manifest.manifest_id {
                    return Err(AppError::trust(format!(
                        "补丁版本不匹配！补丁 base_manifest_id={} 与主清单 manifest_id={} 不一致",
                        base_id, manifest.manifest_id
                    )));
                }
            }
            // Always cross-check every patch entry against the master manifest regardless of base_manifest_id.
            let mmap: HashMap<&str, &ManifestFile> = manifest
                .files
                .iter()
                .map(|f| (f.path.as_str(), f))
                .collect();
            for pf in &patch.files {
                let Some(mf) = mmap.get(pf.path.as_str()) else {
                    return Err(AppError::trust(format!(
                        "补丁文件 '{}' 不在主清单中，拒绝导入",
                        pf.path
                    )));
                };
                if mf.size != pf.size || !constant_time_eq_hex(&mf.hash, &pf.hash) {
                    return Err(AppError::trust(format!(
                        "补丁文件 '{}' 的大小或哈希与主清单不符，拒绝导入",
                        pf.path
                    )));
                }
            }
        }

        let items = patch
            .files
            .into_iter()
            .map(|f| ImportItem {
                rel_path: f.path,
                expected_size: Some(f.size),
                expected_hash: Some(f.hash),
            })
            .collect();
        (patch.algorithm, items)
    } else if let Some((manifest, _)) = &manifest_loaded {
        let matcher = PathMatcher::new(true, &[], &[])?;
        let exclude_set = sidecar_exclude_set(&[]);
        let scan = collect_files(&args.patch, &matcher, false, &exclude_set)?;
        let mmap: HashMap<&str, &ManifestFile> = manifest
            .files
            .iter()
            .map(|f| (f.path.as_str(), f))
            .collect();

        let mut items = Vec::new();
        for f in scan.files {
            let Some(mf) = mmap.get(f.rel_path.as_str()) else {
                return Err(AppError::trust(format!(
                    "无 patch-manifest.json 的补丁目录中存在不在主清单内的文件: {}",
                    f.rel_path
                )));
            };
            items.push(ImportItem {
                rel_path: f.rel_path,
                expected_size: Some(mf.size),
                expected_hash: Some(mf.hash.clone()),
            });
        }
        (manifest.algorithm, items)
    } else if args.allow_unverified {
        if has_trust_flag {
            return Err(AppError::trust(
                "已指定验签/自校验参数 (--verify-key / --require-sig / --require-self-checksum)，禁止在缺少 patch-manifest.json 时使用 --allow-unverified",
            ));
        }
        eprintln!(
            "警告: 既无 patch-manifest.json 也无 --manifest，已启用 --allow-unverified 非校验导入！"
        );
        let matcher = PathMatcher::new(true, &[], &[])?;
        let exclude_set = sidecar_exclude_set(&[]);
        let scan = collect_files(&args.patch, &matcher, false, &exclude_set)?;
        let items = scan
            .files
            .into_iter()
            .map(|f| ImportItem {
                rel_path: f.rel_path,
                expected_size: Some(f.size),
                expected_hash: None,
            })
            .collect();
        (HashAlgo::Sha256, items)
    } else {
        return Err(AppError::trust(
            "补丁目录缺少 patch-manifest.json 且未提供 --manifest（为防误写损坏权重已中止；如确需强制导入请加 --allow-unverified）",
        ));
    };

    if items.is_empty() {
        if !quiet {
            println!("补丁包中没有需要导入的文件。");
        }
        if args.verify_after {
            if !args.dry_run && !args.target.exists() {
                fs::create_dir_all(&args.target)?;
            }
            return run_verify_after(&args, manifest_loaded.as_ref(), quiet);
        }
        return Ok(());
    }

    // Pre-flight check: patch sources exist (no symlinks) & classify existing targets
    struct StagedItem {
        item: ImportItem,
        src_path: PathBuf,
        dst_path: PathBuf,
        src_size: u64,
        old_size: Option<u64>,
        needs_target_hash: bool,
    }

    let mut staged = Vec::with_capacity(items.len());
    let mut precheck_bytes: u64 = 0;
    let mut precheck_files: usize = 0;

    for item in items {
        let src_path = posix_to_fs_path(&args.patch, &item.rel_path)?;
        let src_meta = fs::symlink_metadata(&src_path).map_err(|e| {
            AppError::mismatch(format!("补丁文件缺失或不可读 {}: {e}", item.rel_path))
        })?;
        if src_meta.file_type().is_symlink() {
            return Err(AppError::trust(format!(
                "补丁路径为符号链接，已拒绝读取: {}",
                item.rel_path
            )));
        }
        if !src_meta.is_file() {
            return Err(AppError::mismatch(format!(
                "补丁路径不是普通文件: {}",
                item.rel_path
            )));
        }
        let src_size = src_meta.len();
        if let Some(exp) = item.expected_size {
            if src_size != exp {
                return Err(AppError::mismatch(format!(
                    "补丁文件大小不符: {} (期望 {exp} B, 实际 {src_size} B)",
                    item.rel_path
                )));
            }
        }

        let dst_path = posix_to_fs_path(&args.target, &item.rel_path)?;
        let (old_size, needs_target_hash) = match fs::symlink_metadata(&dst_path) {
            Ok(dm) if dm.file_type().is_symlink() => {
                return Err(AppError::trust(format!(
                    "目标路径为符号链接，已拒绝覆盖: {}",
                    item.rel_path
                )));
            }
            Ok(dm) if dm.is_file() => {
                let dlen = dm.len();
                let eligible = item.expected_size == Some(dlen) && item.expected_hash.is_some();
                if eligible {
                    precheck_bytes = precheck_bytes.saturating_add(dlen);
                    precheck_files += 1;
                }
                (Some(dlen), eligible)
            }
            Ok(_) => {
                return Err(AppError::io_msg(format!(
                    "目标路径已存在且不是普通文件: {}",
                    item.rel_path
                )));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, false),
            Err(e) => {
                return Err(AppError::io_msg(format!(
                    "读取目标文件元数据失败 {}: {e}",
                    item.rel_path
                )));
            }
        };

        staged.push(StagedItem {
            item,
            src_path,
            dst_path,
            src_size,
            old_size,
            needs_target_hash,
        });
    }

    let jobs = args.io.jobs.unwrap_or_else(default_jobs).max(1);
    let precheck_progress = if precheck_files > 0 {
        Some(TransferProgress::new(
            precheck_bytes,
            precheck_files,
            "Precheck",
            quiet,
        ))
    } else {
        None
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .map_err(|e| AppError::io_msg(format!("初始化线程池失败: {e}")))?;

    let actions: Vec<ImportAction> = pool.install(|| {
        staged
            .par_iter()
            .map(|st| {
                let Some(_old_len) = st.old_size else {
                    return ImportAction::Add;
                };
                if !st.needs_target_hash {
                    return ImportAction::Replace;
                }
                let Some(exp_hash) = st.item.expected_hash.as_deref() else {
                    return ImportAction::Replace;
                };
                match hash_file(&st.dst_path, algo, buf_size, |n| {
                    if let Some(p) = &precheck_progress {
                        p.inc(n);
                    }
                }) {
                    Ok((_, dst_hash)) => {
                        if constant_time_eq_hex(&dst_hash, exp_hash) {
                            ImportAction::Skip
                        } else {
                            ImportAction::Replace
                        }
                    }
                    Err(e) => {
                        if let Some(p) = &precheck_progress {
                            p.println(&format!(
                                "[警告] 预检读取目标文件失败，将直接尝试补丁替换 {}: {e}",
                                st.item.rel_path
                            ));
                        }
                        ImportAction::Replace
                    }
                }
            })
            .collect()
    });
    if let Some(p) = &precheck_progress {
        p.finish("done");
    }

    let mut plan = Vec::with_capacity(staged.len());
    let mut space_ops = Vec::new();
    let mut total_transfer_bytes = 0u64;
    let mut count_add = 0usize;
    let mut count_replace = 0usize;
    let mut count_skip = 0usize;

    for (st, action) in staged.into_iter().zip(actions) {
        match action {
            ImportAction::Add => {
                count_add += 1;
                total_transfer_bytes = total_transfer_bytes.saturating_add(st.src_size);
                space_ops.push((st.src_size, None));
            }
            ImportAction::Replace => {
                count_replace += 1;
                total_transfer_bytes = total_transfer_bytes.saturating_add(st.src_size);
                space_ops.push((st.src_size, st.old_size));
            }
            ImportAction::Skip => {
                count_skip += 1;
            }
        }
        plan.push(PlannedImport {
            item: st.item,
            action,
            src_path: st.src_path,
            dst_path: st.dst_path,
            src_size: st.src_size,
            old_size: st.old_size,
        });
    }

    // Conservatively treat unknown same-fs result as true (old file space stays occupied).
    let backup_on_target_fs = match &args.backup_dir {
        Some(bdir) => same_filesystem(&args.target, bdir).unwrap_or(true),
        None => false,
    };
    let (peak_target_bytes, total_old_backup_bytes) =
        compute_import_peak_space(&space_ops, backup_on_target_fs);
    let target_free = available_space_bytes(&args.target)?;

    if args.dry_run {
        println!("增量导入预演 (--dry-run):");
        println!("  补丁目录: {}", args.patch.display());
        println!("  目标目录: {}", args.target.display());
        println!(
            "  计划: 新增 {count_add} | 替换 {count_replace} | 跳过(已健康) {count_skip} | 总传输量: {}",
            human_bytes(total_transfer_bytes)
        );
        println!(
            "  目标盘峰值临时空间估算: {} | 当前可用: {}",
            human_bytes(peak_target_bytes),
            human_bytes(target_free)
        );
        if args.backup_dir.is_some() && count_replace > 0 {
            println!(
                "  旧文件备份总大小: {}（{}）",
                human_bytes(total_old_backup_bytes),
                if backup_on_target_fs {
                    "与目标同盘或未知，已计入目标盘峰值"
                } else {
                    "跨盘备份"
                }
            );
        }
        for p in &plan {
            let tag = match p.action {
                ImportAction::Add => "add",
                ImportAction::Replace => "replace",
                ImportAction::Skip => "skip",
            };
            println!("    [{tag}] {} ({})", p.item.rel_path, human_bytes(p.src_size));
        }
        if target_free < peak_target_bytes {
            eprintln!(
                "警告: 目标盘可用空间 ({}) 小于峰值所需空间 ({})！",
                human_bytes(target_free),
                human_bytes(peak_target_bytes)
            );
        }
        return Ok(());
    }

    if target_free < peak_target_bytes {
        return Err(AppError::io_msg(format!(
            "目标目录可用空间不足以执行原子替换: 峰值需要 {}, 当前可用 {} ({})",
            human_bytes(peak_target_bytes),
            human_bytes(target_free),
            args.target.display()
        )));
    }
    if let Some(backup_dir) = &args.backup_dir {
        if count_replace > 0 && !backup_on_target_fs {
            let backup_free = available_space_bytes(backup_dir)?;
            if backup_free < total_old_backup_bytes {
                return Err(AppError::io_msg(format!(
                    "跨盘备份目录可用空间不足: 需要 {}（旧目标文件总和）, 当前可用 {} ({})",
                    human_bytes(total_old_backup_bytes),
                    human_bytes(backup_free),
                    backup_dir.display()
                )));
            }
        }
        if count_replace > 0 {
            fs::create_dir_all(backup_dir)?;
        }
    }

    fs::create_dir_all(&args.target)?;

    let transfer_count = count_add + count_replace;
    let progress = TransferProgress::new(total_transfer_bytes, transfer_count, "Importing", quiet);
    let mut ok_add = 0usize;
    let mut ok_replace = 0usize;
    let mut failures: Vec<(String, AppError)> = Vec::new();

    for p in plan {
        if p.action == ImportAction::Skip {
            continue;
        }
        progress.set_message(p.item.rel_path.clone());
        let res = import_single_file(
            &p.item,
            &p.src_path,
            &p.dst_path,
            p.src_size,
            p.old_size,
            algo,
            buf_size,
            max_header,
            args.io.strict_dtypes,
            args.skip_header,
            args.backup_dir.as_deref(),
            &progress,
        );
        match res {
            Ok(()) => match p.action {
                ImportAction::Add => ok_add += 1,
                ImportAction::Replace => ok_replace += 1,
                ImportAction::Skip => {}
            },
            Err(e) => {
                progress.println(&format!("[导入失败] {}: {e}", p.item.rel_path));
                failures.push((p.item.rel_path, e));
            }
        }
    }

    progress.finish("done");

    if !quiet {
        println!(
            "增量导入完成: 新增 {ok_add}, 替换 {ok_replace}, 跳过 {count_skip}, 失败 {}",
            failures.len()
        );
    }

    if !failures.is_empty() {
        let has_mismatch = failures.iter().any(|(_, e)| e.is_mismatch());
        let summary_lines: Vec<String> = failures
            .iter()
            .map(|(path, e)| format!("{path}: {e}"))
            .collect();
        let msg = format!(
            "有 {} 个文件导入失败:\n  {}",
            failures.len(),
            summary_lines.join("\n  ")
        );
        if has_mismatch {
            return Err(AppError::mismatch(msg));
        }
        return Err(AppError::io_msg(msg));
    }

    if args.verify_after {
        run_verify_after(&args, manifest_loaded.as_ref(), quiet)?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn import_single_file(
    item: &ImportItem,
    src_path: &Path,
    dst_path: &Path,
    src_size: u64,
    old_size: Option<u64>,
    algo: HashAlgo,
    buf_size: usize,
    max_header: u64,
    strict_dtypes: bool,
    skip_header: bool,
    backup_dir: Option<&Path>,
    progress: &TransferProgress,
) -> AppResult<()> {
    if let Some(parent) = dst_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }

    let (tmp_path, mut dst) = create_new_temp_file(dst_path, false)?;
    let write_and_check = (|| -> AppResult<()> {
        let mut src = File::open(src_path)?;
        let (written, actual_hash) = copy_and_hash(&mut src, &mut dst, algo, buf_size, |n| {
            progress.inc(n)
        })?;
        dst.sync_all()?;
        drop(dst);

        if written != src_size {
            return Err(AppError::mismatch(format!(
                "写入大小不符: 期望 {src_size} B, 实际 {written} B"
            )));
        }
        if let Some(exp_hash) = &item.expected_hash {
            if !constant_time_eq_hex(&actual_hash, exp_hash) {
                return Err(AppError::mismatch(format!(
                    "补丁文件传输校验失败 ({algo} 期望 {exp_hash}, 实际 {actual_hash})"
                )));
            }
        }
        if is_safetensors_file(&item.rel_path) && !skip_header {
            let insp = inspect_safetensors_file(&tmp_path, written, max_header, strict_dtypes);
            if !insp.info.valid {
                return Err(AppError::mismatch(format!(
                    "safetensors 文件头校验失败: {}",
                    insp.info.errors.join("; ")
                )));
            }
        }
        Ok(())
    })();

    if let Err(e) = write_and_check {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    let backed_up_to = if let Some(bdir) = backup_dir {
        if dst_path.exists() {
            let bpath = posix_to_fs_path(bdir, &item.rel_path)?;
            if let Err(e) = move_file_with_fallback(dst_path, &bpath, old_size, buf_size) {
                let _ = fs::remove_file(&tmp_path);
                return Err(AppError::io_msg(format!(
                    "备份原目标文件失败（原文件未被替换）: {e}"
                )));
            }
            Some(bpath)
        } else {
            None
        }
    } else {
        None
    };

    if let Err(e) = fs::rename(&tmp_path, dst_path) {
        let _ = fs::remove_file(&tmp_path);
        if let Some(bpath) = backed_up_to {
            match move_file_with_fallback(&bpath, dst_path, old_size, buf_size) {
                Ok(()) => {
                    return Err(AppError::io_msg(format!(
                        "原子替换目标文件失败（已回滚恢复原文件）: {e}"
                    )));
                }
                Err(rb_err) => {
                    return Err(AppError::io_msg(format!(
                        "原子替换目标文件失败 ({e})，且回滚失败 ({rb_err})；原文件仍保留在备份路径 {}",
                        bpath.display()
                    )));
                }
            }
        }
        return Err(AppError::io_msg(format!("原子替换目标文件失败: {e}")));
    }

    sync_parent_dir(dst_path);
    Ok(())
}

fn run_verify_after(
    args: &ImportArgs,
    manifest_loaded: Option<&(crate::manifest::Manifest, String)>,
    quiet: bool,
) -> AppResult<()> {
    let buf_size = checked_buffer_bytes(args.io.buffer_mb)?;
    let max_header_bytes = checked_max_header_bytes(args.io.max_header_mb)?;

    if !quiet {
        println!("\n正在执行导入后复验 (--verify-after)...");
    }
    if let (Some((manifest, raw_sha)), Some(mp)) = (manifest_loaded, args.manifest.as_ref()) {
        let opts = verify::VerifyOptions {
            quick: false,
            hash_mismatched: false,
            skip_header: args.skip_header,
            skip_index: false,
            strict_extra: false,
            strict_dtypes: args.io.strict_dtypes,
            max_header_bytes,
            jobs: args.io.jobs.unwrap_or_else(default_jobs).max(1),
            buf_size,
            follow_symlinks: false,
            no_default_excludes: false,
            include: Vec::new(),
            exclude: Vec::new(),
            report_path: args.report.clone(),
            bad_list_path: None,
            quiet,
        };
        let mut sidecars = vec![
            mp.clone(),
            checksum_sidecar_path(mp),
            signature_sidecar_path(mp),
        ];
        if let Some(rp) = &args.report {
            sidecars.push(rp.clone());
        }
        verify::run_with_manifest(&args.target, manifest, raw_sha, &opts, &sidecars)
    } else {
        check::run(
            CheckArgs {
                dir: args.target.clone(),
                report: args.report.clone(),
                bad_list: None,
                skip_index: false,
                filter: FilterArgs {
                    include: Vec::new(),
                    exclude: Vec::new(),
                    no_default_excludes: false,
                    follow_symlinks: false,
                },
                io: crate::cli::IoArgs {
                    jobs: args.io.jobs,
                    buffer_mb: args.io.buffer_mb,
                    max_header_mb: args.io.max_header_mb,
                    strict_dtypes: args.io.strict_dtypes,
                },
            },
            quiet,
        )
    }
}
