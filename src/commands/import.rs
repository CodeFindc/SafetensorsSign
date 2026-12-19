use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;

use crate::cli::{CheckArgs, FilterArgs, ImportArgs};
use crate::commands::{check, verify};
use crate::error::{AppError, AppResult};
use crate::fs_util::{
    available_space_bytes, human_bytes, move_file_with_fallback, temp_path_for,
};
use crate::hashing::{constant_time_eq_hex, copy_and_hash, hash_file, HashAlgo};
use crate::manifest::{load_manifest, load_patch_manifest, ManifestFile};
use crate::paths::{collect_files, posix_to_fs_path, sidecar_exclude_set, PathMatcher};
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

pub fn run(args: ImportArgs, quiet: bool) -> AppResult<()> {
    if !args.patch.exists() || !args.patch.is_dir() {
        return Err(AppError::cli(format!(
            "补丁目录不存在或不是目录: {}",
            args.patch.display()
        )));
    }
    if !args.target.exists() {
        fs::create_dir_all(&args.target)?;
    } else if !args.target.is_dir() {
        return Err(AppError::cli(format!(
            "目标路径不是目录: {}",
            args.target.display()
        )));
    }

    let manifest_loaded = match &args.manifest {
        Some(mp) => Some(load_manifest(
            mp,
            args.trust.verify_key.as_deref(),
            args.trust.require_self_checksum,
            args.trust.require_sig,
        )?),
        None => None,
    };

    let patch_manifest_path = args
        .patch_manifest
        .clone()
        .unwrap_or_else(|| args.patch.join("patch-manifest.json"));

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
            } else {
                // Cross-check every patch file entry directly against master manifest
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
        eprintln!("警告: 既无 patch-manifest.json 也无 --manifest，已启用 --allow-unverified 非校验导入！");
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
            return run_verify_after(&args, manifest_loaded.as_ref(), quiet);
        }
        return Ok(());
    }

    let buf_size = args.io.buffer_mb.max(1) * 1024 * 1024;
    let max_header = args.io.max_header_mb.saturating_mul(1024 * 1024);

    // Pre-flight check: patch sources exist & classify add / replace / skip
    let mut plan: Vec<(ImportItem, ImportAction, std::path::PathBuf, std::path::PathBuf, u64)> =
        Vec::new();
    let mut add_bytes = 0u64;
    let mut replace_sizes = Vec::new();
    let mut total_transfer_bytes = 0u64;
    let mut count_add = 0usize;
    let mut count_replace = 0usize;
    let mut count_skip = 0usize;

    for item in items {
        let src_path = posix_to_fs_path(&args.patch, &item.rel_path)?;
        let src_meta = fs::metadata(&src_path).map_err(|e| {
            AppError::mismatch(format!("补丁文件缺失或不可读 {}: {e}", item.rel_path))
        })?;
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
        let action = if dst_path.is_file() {
            let dst_meta = fs::metadata(&dst_path)?;
            if let (Some(exp_size), Some(exp_hash)) =
                (item.expected_size, item.expected_hash.as_deref())
            {
                if dst_meta.len() == exp_size {
                    let (_, dst_hash) = hash_file(&dst_path, algo, buf_size, |_| {})?;
                    if constant_time_eq_hex(&dst_hash, exp_hash) {
                        ImportAction::Skip
                    } else {
                        ImportAction::Replace
                    }
                } else {
                    ImportAction::Replace
                }
            } else {
                ImportAction::Replace
            }
        } else {
            ImportAction::Add
        };

        match action {
            ImportAction::Add => {
                count_add += 1;
                add_bytes = add_bytes.saturating_add(src_size);
                total_transfer_bytes = total_transfer_bytes.saturating_add(src_size);
            }
            ImportAction::Replace => {
                count_replace += 1;
                replace_sizes.push(src_size);
                total_transfer_bytes = total_transfer_bytes.saturating_add(src_size);
            }
            ImportAction::Skip => {
                count_skip += 1;
            }
        }

        plan.push((item, action, src_path, dst_path, src_size));
    }

    // Peak temporary space on target filesystem: all new files + largest single replacement temp file
    replace_sizes.sort_unstable_by(|a, b| b.cmp(a));
    let max_replace = replace_sizes.first().copied().unwrap_or(0);
    let peak_target_bytes = add_bytes.saturating_add(max_replace);
    let total_replace_bytes: u64 = replace_sizes.iter().sum();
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
        for (item, action, _, _, sz) in &plan {
            let tag = match action {
                ImportAction::Add => "add",
                ImportAction::Replace => "replace",
                ImportAction::Skip => "skip",
            };
            println!("    [{tag}] {} ({})", item.rel_path, human_bytes(*sz));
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
        if count_replace > 0 {
            fs::create_dir_all(backup_dir)?;
            let backup_free = available_space_bytes(backup_dir)?;
            if backup_free < total_replace_bytes && !quiet {
                eprintln!(
                    "提示: 备份目录当前可用 {}（若与目标目录跨盘备份，需至少 {}）",
                    human_bytes(backup_free),
                    human_bytes(total_replace_bytes)
                );
            }
        }
    }

    let transfer_count = count_add + count_replace;
    let progress = TransferProgress::new(total_transfer_bytes, transfer_count, "Importing", quiet);
    let mut failures = Vec::new();

    for (item, action, src_path, dst_path, src_size) in plan {
        if action == ImportAction::Skip {
            continue;
        }
        progress.set_message(item.rel_path.clone());
        let res = import_single_file(
            &item,
            &src_path,
            &dst_path,
            src_size,
            algo,
            buf_size,
            max_header,
            args.io.strict_dtypes,
            args.skip_header,
            args.backup_dir.as_deref(),
            &progress,
        );
        if let Err(e) = res {
            progress.println(&format!("[导入失败] {}: {e}", item.rel_path));
            failures.push(format!("{}: {e}", item.rel_path));
        }
    }

    progress.finish("done");

    if !quiet {
        println!(
            "增量导入完成: 新增 {count_add}, 替换 {count_replace}, 跳过 {count_skip}, 失败 {}",
            failures.len()
        );
    }

    if !failures.is_empty() {
        return Err(AppError::mismatch(format!(
            "有 {} 个文件导入失败（原目标文件均保持未被破坏）:\n  {}",
            failures.len(),
            failures.join("\n  ")
        )));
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

    let tmp_path = temp_path_for(dst_path);
    let write_and_check = (|| -> AppResult<()> {
        let mut src = File::open(src_path)?;
        let mut dst = File::create(&tmp_path)?;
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

    if let Some(bdir) = backup_dir {
        if dst_path.exists() {
            let bpath = posix_to_fs_path(bdir, &item.rel_path)?;
            let old_size = fs::metadata(dst_path).ok().map(|m| m.len());
            if let Err(e) = move_file_with_fallback(dst_path, &bpath, old_size) {
                let _ = fs::remove_file(&tmp_path);
                return Err(AppError::io_msg(format!("备份原目标文件失败: {e}")));
            }
        }
    }

    fs::rename(&tmp_path, dst_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        AppError::io_msg(format!("原子替换目标文件失败: {e}"))
    })?;

    Ok(())
}

fn run_verify_after(
    args: &ImportArgs,
    manifest_loaded: Option<&(crate::manifest::Manifest, String)>,
    quiet: bool,
) -> AppResult<()> {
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
            max_header_bytes: args.io.max_header_mb.saturating_mul(1024 * 1024),
            jobs: args.io.jobs.unwrap_or_else(default_jobs).max(1),
            buf_size: args.io.buffer_mb.max(1) * 1024 * 1024,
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
