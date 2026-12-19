use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::cli::ExtractArgs;
use crate::error::{AppError, AppResult};
use crate::fs_util::{
    atomic_write_json, available_space_bytes, checked_buffer_bytes, checked_max_header_bytes,
    create_new_temp_file, human_bytes, now_rfc3339_utc, sync_parent_dir,
};
use crate::hashing::{constant_time_eq_hex, copy_and_hash, hash_file, HashAlgo};
use crate::manifest::{
    compute_patch_id, load_manifest, load_verify_report, FileStatus, ManifestFile, PatchFileEntry,
    PatchManifest, SCHEMA_VERSION,
};
use crate::paths::{
    check_path_collisions, collect_files, normalize_user_list_path, paths_overlap,
    posix_to_fs_path, sidecar_exclude_set, PathMatcher,
};
use crate::progress::{default_jobs, TransferProgress};
use crate::safetensors::{inspect_safetensors_file, is_safetensors_file};
use crate::signing::{sign_file_bytes, write_self_checksum};

#[derive(Debug, Clone)]
struct ExtractCandidate {
    rel_path: String,
    expected_size: Option<u64>,
    expected_hash: Option<String>,
    reason: Option<String>,
}

pub fn run(args: ExtractArgs, quiet: bool) -> AppResult<()> {
    let buf_size = checked_buffer_bytes(args.io.buffer_mb)?;
    let max_header = checked_max_header_bytes(args.io.max_header_mb)?;

    if !args.source.exists() || !args.source.is_dir() {
        return Err(AppError::cli(format!(
            "源目录不存在或不是目录: {}",
            args.source.display()
        )));
    }
    if paths_overlap(&args.source, &args.out) {
        return Err(AppError::cli(format!(
            "输出目录不能与源目录相同或相互嵌套: source={}, out={}",
            args.source.display(),
            args.out.display()
        )));
    }
    if args.report.is_none() && args.list.is_none() && args.filter.include.is_empty() {
        return Err(AppError::cli(
            "请至少提供一种筛选条件：--report <verify-report.json>、--list <files.txt> 或 --include <glob>",
        ));
    }

    let manifest = match &args.manifest {
        Some(mp) => {
            let (m, _) = load_manifest(
                mp,
                args.trust.verify_key.as_deref(),
                args.trust.require_self_checksum,
                args.trust.require_sig,
            )?;
            Some(m)
        }
        None => {
            if args.trust.require_sig
                || args.trust.verify_key.is_some()
                || args.trust.require_self_checksum
            {
                return Err(AppError::trust(
                    "传入了 --verify-key / --require-sig / --require-self-checksum，但未提供 --manifest",
                ));
            }
            None
        }
    };

    let report = match &args.report {
        Some(rp) => Some(load_verify_report(rp)?),
        None => None,
    };

    if let (Some(m), Some(r)) = (&manifest, &report) {
        if m.manifest_id != r.manifest_id {
            return Err(AppError::trust(format!(
                "manifest_id 不匹配！报告来自 {}, 但当前清单为 {}（拒绝跨模型版本提取补丁）",
                r.manifest_id, m.manifest_id
            )));
        }
        if m.algorithm != r.algorithm {
            return Err(AppError::trust(format!(
                "哈希算法不匹配: 报告为 {}, 清单为 {}",
                r.algorithm, m.algorithm
            )));
        }
    }

    let algo: HashAlgo = manifest
        .as_ref()
        .map(|m| m.algorithm)
        .or_else(|| report.as_ref().map(|r| r.algorithm))
        .unwrap_or(args.algo);

    let manifest_map: HashMap<&str, &ManifestFile> = manifest
        .as_ref()
        .map(|m| m.files.iter().map(|f| (f.path.as_str(), f)).collect())
        .unwrap_or_default();

    let matcher = PathMatcher::new(
        !args.filter.no_default_excludes,
        &args.filter.include,
        &args.filter.exclude,
    )?;
    let has_glob_narrow = !args.filter.include.is_empty() || !args.filter.exclude.is_empty();

    let mut candidates: BTreeMap<String, ExtractCandidate> = BTreeMap::new();

    if let Some(r) = &report {
        let wanted: HashSet<FileStatus> = args.statuses.iter().copied().collect();
        for entry in &r.files {
            if !wanted.contains(&entry.status) {
                continue;
            }
            if has_glob_narrow && !matcher.is_included(&entry.path) {
                continue;
            }
            let (exp_size, exp_hash) = if manifest.is_some() {
                let Some(mf) = manifest_map.get(entry.path.as_str()) else {
                    return Err(AppError::trust(format!(
                        "报告中的路径 '{}' 不在主清单中，拒绝提取",
                        entry.path
                    )));
                };
                (Some(mf.size), Some(mf.hash.clone()))
            } else {
                (entry.expected_size, entry.expected_hash.clone())
            };
            candidates.insert(
                entry.path.clone(),
                ExtractCandidate {
                    rel_path: entry.path.clone(),
                    expected_size: exp_size,
                    expected_hash: exp_hash,
                    reason: Some(entry.status.as_str().to_string()),
                },
            );
        }
    }

    if let Some(list_path) = &args.list {
        let text = fs::read_to_string(list_path).map_err(|e| {
            AppError::io_msg(format!("读取文件列表 {} 失败: {e}", list_path.display()))
        })?;
        for (line_no, raw_line) in text.lines().enumerate() {
            let trimmed = raw_line.trim().trim_start_matches('\u{feff}');
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let rel = normalize_user_list_path(trimmed).map_err(|e| {
                AppError::trust(format!(
                    "文件列表 {} 第 {} 行路径非法: {e}",
                    list_path.display(),
                    line_no + 1
                ))
            })?;
            if has_glob_narrow && !matcher.is_included(&rel) {
                continue;
            }
            let (exp_size, exp_hash) = if manifest.is_some() {
                let Some(mf) = manifest_map.get(rel.as_str()) else {
                    return Err(AppError::trust(format!(
                        "文件列表中的路径 '{rel}' 不在主清单中，拒绝提取"
                    )));
                };
                (Some(mf.size), Some(mf.hash.clone()))
            } else {
                (None, None)
            };
            candidates
                .entry(rel.clone())
                .or_insert(ExtractCandidate {
                    rel_path: rel,
                    expected_size: exp_size,
                    expected_hash: exp_hash,
                    reason: Some("list".to_string()),
                });
        }
    }

    if report.is_none() && args.list.is_none() {
        if let Some(m) = &manifest {
            for mf in &m.files {
                if matcher.is_included(&mf.path) {
                    candidates.insert(
                        mf.path.clone(),
                        ExtractCandidate {
                            rel_path: mf.path.clone(),
                            expected_size: Some(mf.size),
                            expected_hash: Some(mf.hash.clone()),
                            reason: Some("filter".to_string()),
                        },
                    );
                }
            }
        } else {
            let exclude_set = sidecar_exclude_set(&[]);
            let scan = collect_files(
                &args.source,
                &matcher,
                args.filter.follow_symlinks,
                &exclude_set,
            )?;
            for f in scan.files {
                candidates.insert(
                    f.rel_path.clone(),
                    ExtractCandidate {
                        rel_path: f.rel_path,
                        expected_size: Some(f.size),
                        expected_hash: None,
                        reason: Some("filter".to_string()),
                    },
                );
            }
        }
    }

    check_path_collisions(candidates.keys().map(String::as_str))?;

    if candidates.is_empty() {
        if !quiet {
            println!("没有匹配到需要提取的文件。");
        }
        return Ok(());
    }

    let mut missing_in_source = Vec::new();
    let mut plan: Vec<(ExtractCandidate, PathBuf, u64)> = Vec::new();
    for cand in candidates.into_values() {
        let src_path = posix_to_fs_path(&args.source, &cand.rel_path)?;
        let meta_res = if args.filter.follow_symlinks {
            fs::metadata(&src_path)
        } else {
            fs::symlink_metadata(&src_path)
        };
        match meta_res {
            Ok(meta) if !args.filter.follow_symlinks && meta.file_type().is_symlink() => {
                return Err(AppError::trust(format!(
                    "源路径为符号链接，已拒绝跟随: {}（如需跟随请加 --follow-symlinks）",
                    cand.rel_path
                )));
            }
            Ok(meta) if meta.is_file() => {
                if let Some(exp) = cand.expected_size {
                    if meta.len() != exp {
                        return Err(AppError::mismatch(format!(
                            "源目录文件大小与期望不符: {} (期望 {exp} B, 实际 {} B)",
                            cand.rel_path,
                            meta.len()
                        )));
                    }
                }
                plan.push((cand, src_path, meta.len()));
            }
            _ => missing_in_source.push(cand.rel_path),
        }
    }
    if !missing_in_source.is_empty() {
        return Err(AppError::mismatch(format!(
            "源目录缺少以下 {} 个待提取文件: {}",
            missing_in_source.len(),
            missing_in_source.join(", ")
        )));
    }

    let jobs = args.io.jobs.unwrap_or_else(default_jobs).max(1);

    // Parallel pre-check with progress for already-present files in --out (resume support)
    let mut precheck_bytes: u64 = 0;
    let mut precheck_candidates: Vec<bool> = Vec::with_capacity(plan.len());
    for (cand, _, src_size) in &plan {
        let dst_path = posix_to_fs_path(&args.out, &cand.rel_path)?;
        let eligible = if !args.overwrite && dst_path.exists() {
            if let Ok(dm) = fs::symlink_metadata(&dst_path) {
                dm.is_file()
                    && !dm.file_type().is_symlink()
                    && cand.expected_size == Some(dm.len())
                    && cand.expected_hash.is_some()
            } else {
                false
            }
        } else {
            false
        };
        if eligible {
            precheck_bytes = precheck_bytes.saturating_add(*src_size);
        }
        precheck_candidates.push(eligible);
    }

    let precheck_count = precheck_candidates.iter().filter(|&&b| b).count();
    let precheck_progress = if precheck_count > 0 {
        Some(TransferProgress::new(
            precheck_bytes,
            precheck_count,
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

    let skip_flags: Vec<Option<bool>> = pool.install(|| {
        plan.par_iter()
            .zip(precheck_candidates.par_iter())
            .map(|((cand, _, src_size), &eligible)| {
                if !eligible {
                    return None;
                }
                let dst_path = posix_to_fs_path(&args.out, &cand.rel_path).ok()?;
                let exp_hash = cand.expected_hash.as_deref()?;
                let (_, h) = hash_file(&dst_path, algo, buf_size, |n| {
                    if let Some(p) = &precheck_progress {
                        p.inc(n);
                    }
                })
                .ok()?;
                if !constant_time_eq_hex(&h, exp_hash) {
                    return Some(false);
                }
                if is_safetensors_file(&cand.rel_path) && !args.skip_header {
                    let insp = inspect_safetensors_file(
                        &dst_path,
                        *src_size,
                        max_header,
                        args.io.strict_dtypes,
                    );
                    if !insp.info.valid {
                        return Some(false);
                    }
                    Some(true)
                } else {
                    Some(true)
                }
            })
            .collect()
    });
    if let Some(p) = &precheck_progress {
        p.finish("done");
    }

    let mut to_copy: Vec<(ExtractCandidate, PathBuf, u64)> = Vec::new();
    let mut already_valid: Vec<PatchFileEntry> = Vec::new();
    let mut bytes_to_copy: u64 = 0;

    for ((cand, src_path, src_size), skip_opt) in plan.into_iter().zip(skip_flags) {
        if skip_opt == Some(true) {
            let st_valid = if is_safetensors_file(&cand.rel_path) && !args.skip_header {
                Some(true)
            } else {
                None
            };
            already_valid.push(PatchFileEntry {
                path: cand.rel_path,
                size: src_size,
                hash: cand.expected_hash.unwrap_or_default(),
                reason: cand.reason,
                safetensors_valid: st_valid,
            });
        } else {
            bytes_to_copy = bytes_to_copy.saturating_add(src_size);
            to_copy.push((cand, src_path, src_size));
        }
    }

    let free_space = available_space_bytes(&args.out)?;
    if args.dry_run {
        println!("提取预演 (--dry-run):");
        println!("  源目录: {}", args.source.display());
        println!("  输出目录: {}", args.out.display());
        println!(
            "  待拷贝: {} 个文件 ({}) | 已有效跳过: {} 个文件",
            to_copy.len(),
            human_bytes(bytes_to_copy),
            already_valid.len()
        );
        println!("  输出磁盘可用空间: {}", human_bytes(free_space));
        for (c, _, sz) in &to_copy {
            println!(
                "    [copy] {} ({}, 原因: {})",
                c.rel_path,
                human_bytes(*sz),
                c.reason.as_deref().unwrap_or("-")
            );
        }
        for e in &already_valid {
            println!("    [skip] {} ({})", e.path, human_bytes(e.size));
        }
        if free_space < bytes_to_copy {
            eprintln!(
                "警告: 输出目录可用空间 ({}) 小于待拷贝总量 ({})！",
                human_bytes(free_space),
                human_bytes(bytes_to_copy)
            );
        }
        return Ok(());
    }

    if free_space < bytes_to_copy {
        return Err(AppError::io_msg(format!(
            "输出目录可用空间不足: 需要 {}, 可用 {} ({})",
            human_bytes(bytes_to_copy),
            human_bytes(free_space),
            args.out.display()
        )));
    }

    fs::create_dir_all(&args.out)?;
    let progress = TransferProgress::new(bytes_to_copy, to_copy.len(), "Extracting", quiet);
    let mut extracted = already_valid;

    for (cand, src_path, src_size) in to_copy {
        progress.set_message(cand.rel_path.clone());
        let dst_path = posix_to_fs_path(&args.out, &cand.rel_path)?;
        let entry = copy_and_verify_one(
            &src_path,
            &dst_path,
            &cand,
            src_size,
            algo,
            buf_size,
            max_header,
            args.io.strict_dtypes,
            args.skip_header,
            &progress,
        )?;
        extracted.push(entry);
    }

    progress.finish("done");
    extracted.sort_by(|a, b| a.path.cmp(&b.path));

    let total_bytes: u64 = extracted
        .iter()
        .try_fold(0u64, |acc, e| acc.checked_add(e.size))
        .ok_or_else(|| AppError::io_msg("补丁总字节数溢出"))?;
    let base_manifest_id = manifest
        .as_ref()
        .map(|m| m.manifest_id.clone())
        .or_else(|| report.as_ref().map(|r| r.manifest_id.clone()));
    let source_report_id = report.as_ref().map(|r| r.report_id.clone());
    let patch_id = compute_patch_id(base_manifest_id.as_deref(), algo, &extracted);

    let patch_manifest = PatchManifest {
        schema_version: SCHEMA_VERSION,
        patch_id: patch_id.clone(),
        created_at: now_rfc3339_utc(),
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        base_manifest_id,
        source_report_id,
        algorithm: algo,
        total_files: extracted.len(),
        total_bytes,
        files: extracted,
    };

    let patch_manifest_path = args.out.join("patch-manifest.json");
    let raw_bytes = atomic_write_json(&patch_manifest_path, &patch_manifest)?;
    let sha_path = write_self_checksum(&patch_manifest_path, &raw_bytes)?;
    let sig_path = match &args.sign_key {
        Some(pk) => Some(sign_file_bytes(&patch_manifest_path, &raw_bytes, pk)?),
        None => None,
    };

    if !quiet {
        println!("补丁提取完成:");
        println!("  输出目录: {}", args.out.display());
        println!("  补丁清单: {}", patch_manifest_path.display());
        println!("  自校验文件: {}", sha_path.display());
        if let Some(sp) = sig_path {
            println!("  签名文件: {}", sp.display());
        }
        println!("  patch_id: {patch_id}");
        println!(
            "  文件数: {} | 总大小: {}",
            patch_manifest.total_files,
            human_bytes(patch_manifest.total_bytes)
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_and_verify_one(
    src_path: &Path,
    dst_path: &Path,
    cand: &ExtractCandidate,
    src_size: u64,
    algo: HashAlgo,
    buf_size: usize,
    max_header: u64,
    strict_dtypes: bool,
    skip_header: bool,
    progress: &TransferProgress,
) -> AppResult<PatchFileEntry> {
    if let Some(parent) = dst_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }

    let (tmp_path, mut dst) = create_new_temp_file(dst_path, false)?;
    let copy_res = (|| -> AppResult<(u64, String, Option<bool>)> {
        let mut src = File::open(src_path)?;
        let (written, actual_hash) = copy_and_hash(&mut src, &mut dst, algo, buf_size, |n| {
            progress.inc(n)
        })?;
        dst.sync_all()?;
        drop(dst);

        if written != src_size {
            return Err(AppError::io_msg(format!(
                "拷贝期间大小变化 ({}): 期望 {src_size}, 实际 {written}",
                cand.rel_path
            )));
        }
        if let Some(exp_hash) = &cand.expected_hash {
            if !constant_time_eq_hex(&actual_hash, exp_hash) {
                return Err(AppError::mismatch(format!(
                    "源端文件哈希与清单不符（拒绝提取已损坏源权重）: {} (期望 {exp_hash}, 实际 {actual_hash})",
                    cand.rel_path
                )));
            }
        }

        let st_valid = if is_safetensors_file(&cand.rel_path) && !skip_header {
            let insp = inspect_safetensors_file(&tmp_path, written, max_header, strict_dtypes);
            if !insp.info.valid {
                return Err(AppError::mismatch(format!(
                    "提取的 safetensors 文件头校验失败: {} ({})",
                    cand.rel_path,
                    insp.info.errors.join("; ")
                )));
            }
            if !insp.info.warnings.is_empty() {
                for w in &insp.info.warnings {
                    progress.println(&format!("[警告] {}: {w}", cand.rel_path));
                }
            }
            Some(true)
        } else {
            None
        };

        fs::rename(&tmp_path, dst_path)?;
        sync_parent_dir(dst_path);
        Ok((written, actual_hash, st_valid))
    })();

    match copy_res {
        Ok((written, actual_hash, st_valid)) => Ok(PatchFileEntry {
            path: cand.rel_path.clone(),
            size: written,
            hash: actual_hash,
            reason: cand.reason.clone(),
            safetensors_valid: st_valid,
        }),
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            Err(e)
        }
    }
}
