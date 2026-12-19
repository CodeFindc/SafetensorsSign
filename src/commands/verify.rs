use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::cli::VerifyArgs;
use crate::error::{AppError, AppResult};
use crate::fs_util::{
    atomic_write_bytes, atomic_write_json, checked_buffer_bytes, checked_max_header_bytes,
    human_bytes, now_rfc3339_utc,
};
use crate::hashing::{constant_time_eq_hex, hash_file};
use crate::manifest::{
    compute_report_id, load_manifest, FileStatus, Manifest, VerifyFileEntry, VerifyMode,
    VerifyReport, VerifySummary, SCHEMA_VERSION,
};
use crate::paths::{collect_files, posix_to_fs_path, sidecar_exclude_set, PathMatcher};
use crate::progress::{default_jobs, TransferProgress};
use crate::safetensors::{
    inspect_safetensors_file, is_index_file, is_safetensors_file, validate_index_file,
    SafetensorsInspection,
};
use crate::signing::{checksum_sidecar_path, signature_sidecar_path};

pub struct VerifyOptions {
    pub quick: bool,
    pub hash_mismatched: bool,
    pub skip_header: bool,
    pub skip_index: bool,
    pub strict_extra: bool,
    pub strict_dtypes: bool,
    pub max_header_bytes: u64,
    pub jobs: usize,
    pub buf_size: usize,
    pub follow_symlinks: bool,
    pub no_default_excludes: bool,
    pub include: Vec<String>,
    pub exclude: Vec<String>,
    pub report_path: Option<PathBuf>,
    pub bad_list_path: Option<PathBuf>,
    pub quiet: bool,
}

pub fn run(args: VerifyArgs, quiet: bool) -> AppResult<()> {
    let buf_size = checked_buffer_bytes(args.io.buffer_mb)?;
    let max_header_bytes = checked_max_header_bytes(args.io.max_header_mb)?;

    let (manifest, raw_sha256) = load_manifest(
        &args.manifest,
        args.trust.verify_key.as_deref(),
        args.trust.require_self_checksum,
        args.trust.require_sig,
    )?;

    let opts = VerifyOptions {
        quick: args.quick,
        hash_mismatched: args.hash_mismatched,
        skip_header: args.skip_header,
        skip_index: args.skip_index,
        strict_extra: args.strict_extra,
        strict_dtypes: args.io.strict_dtypes,
        max_header_bytes,
        jobs: args.io.jobs.unwrap_or_else(default_jobs).max(1),
        buf_size,
        follow_symlinks: args.filter.follow_symlinks,
        no_default_excludes: args.filter.no_default_excludes,
        include: args.filter.include,
        exclude: args.filter.exclude,
        report_path: args.report,
        bad_list_path: args.bad_list,
        quiet,
    };

    let mut sidecars = vec![
        args.manifest.clone(),
        checksum_sidecar_path(&args.manifest),
        signature_sidecar_path(&args.manifest),
    ];
    if let Some(p) = &opts.report_path {
        sidecars.push(p.clone());
    }
    if let Some(p) = &opts.bad_list_path {
        sidecars.push(p.clone());
    }

    run_with_manifest(&args.dir, &manifest, &raw_sha256, &opts, &sidecars)
}

pub fn run_with_manifest(
    target_dir: &Path,
    manifest: &Manifest,
    source_manifest_sha256: &str,
    opts: &VerifyOptions,
    sidecars: &[PathBuf],
) -> AppResult<()> {
    if !target_dir.exists() {
        return Err(AppError::io_msg(format!(
            "目标目录不存在: {}",
            target_dir.display()
        )));
    }
    if !target_dir.is_dir() {
        return Err(AppError::cli(format!(
            "目标路径不是目录: {}",
            target_dir.display()
        )));
    }

    let is_subset = !opts.include.is_empty() || !opts.exclude.is_empty();
    let matcher = PathMatcher::new(!opts.no_default_excludes, &opts.include, &opts.exclude)?;

    let selected: Vec<_> = if is_subset {
        manifest
            .files
            .iter()
            .filter(|f| matcher.is_included(&f.path))
            .collect()
    } else {
        manifest.files.iter().collect()
    };

    let total_bytes: u64 = if opts.quick {
        0
    } else {
        selected
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(f.size))
    };
    let progress = TransferProgress::new(
        total_bytes,
        selected.len(),
        if opts.quick {
            "QuickVerify"
        } else {
            "Verifying"
        },
        opts.quiet,
    );

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.jobs)
        .build()
        .map_err(|e| AppError::io_msg(format!("初始化线程池失败: {e}")))?;

    let results: Vec<(VerifyFileEntry, Option<SafetensorsInspection>)> = pool.install(|| {
        selected
            .par_iter()
            .map(|mf| verify_single_file(target_dir, mf, manifest, opts, &progress))
            .collect()
    });

    progress.finish("done");

    let mut entries = Vec::with_capacity(results.len());
    let mut shard_inspections: HashMap<String, SafetensorsInspection> = HashMap::new();
    let mut present_files: BTreeSet<String> = BTreeSet::new();
    let mut manifest_path_set: BTreeSet<String> = BTreeSet::new();

    for mf in &manifest.files {
        manifest_path_set.insert(mf.path.clone());
    }

    for (entry, insp) in results {
        if entry.status != FileStatus::Missing {
            present_files.insert(entry.path.clone());
        }
        if let Some(i) = insp {
            shard_inspections.insert(entry.path.clone(), i);
        }
        entries.push(entry);
    }

    let mut index_summaries = Vec::new();
    if !opts.skip_index && !is_subset {
        let entry_idx: HashMap<String, usize> = entries
            .iter()
            .enumerate()
            .map(|(idx, e)| (e.path.clone(), idx))
            .collect();
        let status_map: HashMap<String, FileStatus> = entries
            .iter()
            .map(|e| (e.path.clone(), e.status))
            .collect();

        for mf in &manifest.files {
            if !is_index_file(&mf.path) || !present_files.contains(&mf.path) {
                continue;
            }
            let summary =
                validate_index_file(target_dir, &mf.path, &shard_inspections, &present_files);
            if !summary.valid {
                let has_index_own_error = !summary.index_errors.is_empty();
                let references_unknown = summary
                    .bad_shards
                    .iter()
                    .any(|s| !manifest_path_set.contains(s));
                let has_missing_tensor_on_ok_shard = summary.missing_tensor_shards.iter().any(|s| {
                    matches!(
                        status_map.get(s),
                        Some(FileStatus::Ok | FileStatus::QuickOk)
                    )
                });
                if let Some(&idx) = entry_idx.get(&mf.path) {
                    if matches!(entries[idx].status, FileStatus::Ok | FileStatus::QuickOk) {
                        if has_index_own_error
                            || references_unknown
                            || has_missing_tensor_on_ok_shard
                        {
                            entries[idx].status = FileStatus::IndexMismatch;
                            entries[idx].reasons.extend(summary.errors.clone());
                        } else {
                            entries[idx].warnings.push(format!(
                                "索引关联的 {} 个分片存在缺失或损坏",
                                summary.bad_shards.len()
                            ));
                        }
                    }
                }
            }
            index_summaries.push(summary);
        }
    }

    let exclude_set = sidecar_exclude_set(sidecars);
    let scan = collect_files(target_dir, &matcher, opts.follow_symlinks, &exclude_set)?;
    for f in scan.files {
        if !manifest_path_set.contains(&f.rel_path) {
            entries.push(VerifyFileEntry {
                path: f.rel_path,
                status: FileStatus::Extra,
                expected_size: None,
                actual_size: Some(f.size),
                expected_hash: None,
                actual_hash: None,
                reasons: vec!["目标目录存在清单外文件".to_string()],
                warnings: Vec::new(),
            });
        }
    }

    entries.sort_by(|a, b| a.path.cmp(&b.path));

    let mut summary = VerifySummary::default();
    let mut bad_paths = Vec::new();
    for e in &entries {
        match e.status {
            FileStatus::Ok => {
                summary.ok += 1;
                summary.bytes_ok = summary.bytes_ok.saturating_add(e.expected_size.unwrap_or(0));
            }
            FileStatus::QuickOk => {
                summary.quick_ok += 1;
                summary.bytes_ok = summary.bytes_ok.saturating_add(e.expected_size.unwrap_or(0));
            }
            FileStatus::Missing => {
                summary.missing += 1;
                summary.files_to_transfer += 1;
                summary.bytes_to_transfer = summary
                    .bytes_to_transfer
                    .saturating_add(e.expected_size.unwrap_or(0));
                bad_paths.push(e.path.clone());
            }
            FileStatus::SizeMismatch => {
                summary.size_mismatch += 1;
                summary.files_to_transfer += 1;
                summary.bytes_to_transfer = summary
                    .bytes_to_transfer
                    .saturating_add(e.expected_size.unwrap_or(0));
                bad_paths.push(e.path.clone());
            }
            FileStatus::HeaderInvalid => {
                summary.header_invalid += 1;
                summary.files_to_transfer += 1;
                summary.bytes_to_transfer = summary
                    .bytes_to_transfer
                    .saturating_add(e.expected_size.unwrap_or(0));
                bad_paths.push(e.path.clone());
            }
            FileStatus::HashMismatch => {
                summary.hash_mismatch += 1;
                summary.files_to_transfer += 1;
                summary.bytes_to_transfer = summary
                    .bytes_to_transfer
                    .saturating_add(e.expected_size.unwrap_or(0));
                bad_paths.push(e.path.clone());
            }
            FileStatus::IndexMismatch => {
                summary.index_mismatch += 1;
                summary.files_to_transfer += 1;
                summary.bytes_to_transfer = summary
                    .bytes_to_transfer
                    .saturating_add(e.expected_size.unwrap_or(0));
                bad_paths.push(e.path.clone());
            }
            FileStatus::IoError => {
                summary.io_error += 1;
                summary.files_to_transfer += 1;
                summary.bytes_to_transfer = summary
                    .bytes_to_transfer
                    .saturating_add(e.expected_size.unwrap_or(0));
                bad_paths.push(e.path.clone());
            }
            FileStatus::Extra => {
                summary.extra += 1;
            }
        }
    }

    let mode = if opts.quick {
        VerifyMode::Quick
    } else {
        VerifyMode::Full
    };
    let report_id = compute_report_id(&manifest.manifest_id, mode, &entries);
    let report = VerifyReport {
        schema_version: SCHEMA_VERSION,
        report_id,
        created_at: now_rfc3339_utc(),
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        manifest_id: manifest.manifest_id.clone(),
        source_manifest_sha256: source_manifest_sha256.to_string(),
        algorithm: manifest.algorithm,
        verify_mode: mode,
        target_dir: target_dir.display().to_string(),
        summary: summary.clone(),
        index_summaries,
        files: entries,
    };

    if let Some(rp) = &opts.report_path {
        atomic_write_json(rp, &report)?;
        if !opts.quiet {
            println!("已写入校验报告: {}", rp.display());
        }
    }
    if let Some(bp) = &opts.bad_list_path {
        let content: String = bad_paths.iter().map(|p| format!("{p}\n")).collect();
        atomic_write_bytes(bp, content.as_bytes())?;
        if !opts.quiet {
            println!("已写入异常文件列表: {}", bp.display());
        }
    }

    if !opts.quiet {
        print_verify_summary(&report, opts.strict_extra);
    }

    if summary.files_to_transfer > 0 {
        return Err(AppError::mismatch(format!(
            "校验未通过: 共 {} 个文件异常/缺失，需重新拷贝 {}",
            summary.files_to_transfer,
            human_bytes(summary.bytes_to_transfer)
        )));
    }
    if opts.strict_extra && summary.extra > 0 {
        return Err(AppError::mismatch(format!(
            "校验未通过 (--strict-extra): 发现 {} 个清单外多余文件",
            summary.extra
        )));
    }

    Ok(())
}

fn verify_single_file(
    target_dir: &Path,
    mf: &crate::manifest::ManifestFile,
    manifest: &Manifest,
    opts: &VerifyOptions,
    progress: &TransferProgress,
) -> (VerifyFileEntry, Option<SafetensorsInspection>) {
    let full_path = match posix_to_fs_path(target_dir, &mf.path) {
        Ok(p) => p,
        Err(e) => {
            if !opts.quick {
                progress.inc(mf.size);
            }
            return (
                VerifyFileEntry {
                    path: mf.path.clone(),
                    status: FileStatus::IoError,
                    expected_size: Some(mf.size),
                    actual_size: None,
                    expected_hash: Some(mf.hash.clone()),
                    actual_hash: None,
                    reasons: vec![e.to_string()],
                    warnings: Vec::new(),
                },
                None,
            );
        }
    };

    let meta_res = if opts.follow_symlinks {
        fs::metadata(&full_path)
    } else {
        fs::symlink_metadata(&full_path)
    };

    let meta = match meta_res {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if !opts.quick {
                progress.inc(mf.size);
            }
            return (
                VerifyFileEntry {
                    path: mf.path.clone(),
                    status: FileStatus::Missing,
                    expected_size: Some(mf.size),
                    actual_size: None,
                    expected_hash: Some(mf.hash.clone()),
                    actual_hash: None,
                    reasons: vec!["文件不存在".to_string()],
                    warnings: Vec::new(),
                },
                None,
            );
        }
        Err(e) => {
            if !opts.quick {
                progress.inc(mf.size);
            }
            return (
                VerifyFileEntry {
                    path: mf.path.clone(),
                    status: FileStatus::IoError,
                    expected_size: Some(mf.size),
                    actual_size: None,
                    expected_hash: Some(mf.hash.clone()),
                    actual_hash: None,
                    reasons: vec![format!("读取元数据失败: {e}")],
                    warnings: Vec::new(),
                },
                None,
            );
        }
    };

    if !opts.follow_symlinks && meta.file_type().is_symlink() {
        if !opts.quick {
            progress.inc(mf.size);
        }
        return (
            VerifyFileEntry {
                path: mf.path.clone(),
                status: FileStatus::IoError,
                expected_size: Some(mf.size),
                actual_size: None,
                expected_hash: Some(mf.hash.clone()),
                actual_hash: None,
                reasons: vec!["目标路径为符号链接，已拒绝跟随（如需跟随请加 --follow-symlinks）".to_string()],
                warnings: Vec::new(),
            },
            None,
        );
    }

    if !meta.is_file() {
        if !opts.quick {
            progress.inc(mf.size);
        }
        return (
            VerifyFileEntry {
                path: mf.path.clone(),
                status: FileStatus::IoError,
                expected_size: Some(mf.size),
                actual_size: None,
                expected_hash: Some(mf.hash.clone()),
                actual_hash: None,
                reasons: vec!["目标路径不是普通文件".to_string()],
                warnings: Vec::new(),
            },
            None,
        );
    }

    let actual_size = meta.len();
    let is_st = is_safetensors_file(&mf.path);
    let mut warnings = Vec::new();
    let mut inspection = None;

    if actual_size != mf.size {
        let mut reasons = vec![format!("大小不符: 期望 {} B, 实际 {actual_size} B", mf.size)];
        if is_st && !opts.skip_header {
            let insp = inspect_safetensors_file(
                &full_path,
                actual_size,
                opts.max_header_bytes,
                opts.strict_dtypes,
            );
            if !insp.info.valid {
                reasons.extend(insp.info.errors.clone());
            }
            warnings.extend(insp.info.warnings.clone());
            inspection = Some(insp);
        }
        let actual_hash = if !opts.quick && opts.hash_mismatched {
            match hash_file(&full_path, manifest.algorithm, opts.buf_size, |_| {}) {
                Ok((_, h)) => Some(h),
                Err(e) => {
                    reasons.push(format!("哈希读取失败: {e}"));
                    None
                }
            }
        } else {
            None
        };
        if !opts.quick {
            progress.inc(mf.size);
        }
        return (
            VerifyFileEntry {
                path: mf.path.clone(),
                status: FileStatus::SizeMismatch,
                expected_size: Some(mf.size),
                actual_size: Some(actual_size),
                expected_hash: Some(mf.hash.clone()),
                actual_hash,
                reasons,
                warnings,
            },
            inspection,
        );
    }

    if is_st && !opts.skip_header {
        let insp = inspect_safetensors_file(
            &full_path,
            actual_size,
            opts.max_header_bytes,
            opts.strict_dtypes,
        );
        warnings.extend(insp.info.warnings.clone());
        let mut header_reasons = Vec::new();
        if !insp.info.valid {
            header_reasons.extend(insp.info.errors.clone());
        }
        if let Some(exp_st) = &mf.safetensors {
            if !exp_st.header_sha256.is_empty()
                && !insp.info.header_sha256.is_empty()
                && !constant_time_eq_hex(&exp_st.header_sha256, &insp.info.header_sha256)
            {
                header_reasons.push(format!(
                    "header_sha256 不符: 期望 {}, 实际 {}",
                    exp_st.header_sha256, insp.info.header_sha256
                ));
            }
        }
        if !header_reasons.is_empty() {
            if !opts.quick {
                progress.inc(mf.size);
            }
            return (
                VerifyFileEntry {
                    path: mf.path.clone(),
                    status: FileStatus::HeaderInvalid,
                    expected_size: Some(mf.size),
                    actual_size: Some(actual_size),
                    expected_hash: Some(mf.hash.clone()),
                    actual_hash: None,
                    reasons: header_reasons,
                    warnings,
                },
                Some(insp),
            );
        }
        inspection = Some(insp);
    }

    if opts.quick {
        return (
            VerifyFileEntry {
                path: mf.path.clone(),
                status: FileStatus::QuickOk,
                expected_size: Some(mf.size),
                actual_size: Some(actual_size),
                expected_hash: Some(mf.hash.clone()),
                actual_hash: None,
                reasons: Vec::new(),
                warnings,
            },
            inspection,
        );
    }

    match hash_file(&full_path, manifest.algorithm, opts.buf_size, |n| {
        progress.inc(n)
    }) {
        Ok((read_bytes, actual_hash)) => {
            if read_bytes != mf.size {
                return (
                    VerifyFileEntry {
                        path: mf.path.clone(),
                        status: FileStatus::SizeMismatch,
                        expected_size: Some(mf.size),
                        actual_size: Some(read_bytes),
                        expected_hash: Some(mf.hash.clone()),
                        actual_hash: Some(actual_hash),
                        reasons: vec![format!(
                            "读取期间文件大小变化: 期望 {} B, 实际读取 {read_bytes} B",
                            mf.size
                        )],
                        warnings,
                    },
                    inspection,
                );
            }
            if !constant_time_eq_hex(&mf.hash, &actual_hash) {
                return (
                    VerifyFileEntry {
                        path: mf.path.clone(),
                        status: FileStatus::HashMismatch,
                        expected_size: Some(mf.size),
                        actual_size: Some(actual_size),
                        expected_hash: Some(mf.hash.clone()),
                        actual_hash: Some(actual_hash.clone()),
                        reasons: vec![format!(
                            "{} 哈希不符（疑似拷贝静默损坏/比特翻转）: 期望 {}, 实际 {actual_hash}",
                            manifest.algorithm, mf.hash
                        )],
                        warnings,
                    },
                    inspection,
                );
            }
            (
                VerifyFileEntry {
                    path: mf.path.clone(),
                    status: FileStatus::Ok,
                    expected_size: Some(mf.size),
                    actual_size: Some(actual_size),
                    expected_hash: Some(mf.hash.clone()),
                    actual_hash: Some(actual_hash),
                    reasons: Vec::new(),
                    warnings,
                },
                inspection,
            )
        }
        Err(e) => (
            VerifyFileEntry {
                path: mf.path.clone(),
                status: FileStatus::IoError,
                expected_size: Some(mf.size),
                actual_size: Some(actual_size),
                expected_hash: Some(mf.hash.clone()),
                actual_hash: None,
                reasons: vec![format!("读取文件内容失败: {e}")],
                warnings,
            },
            inspection,
        ),
    }
}

fn print_verify_summary(report: &VerifyReport, strict_extra: bool) {
    let s = &report.summary;
    let mode_label = match report.verify_mode {
        VerifyMode::Full => "全量校验 (full)",
        VerifyMode::Quick => "快检模式 (quick，未读取文件体)",
    };
    println!("校验汇总 [{mode_label} | 算法: {}]:", report.algorithm);
    println!("  manifest_id: {}", report.manifest_id);
    match report.verify_mode {
        VerifyMode::Full => println!("  ok: {} ({})", s.ok, human_bytes(s.bytes_ok)),
        VerifyMode::Quick => println!("  quick_ok: {} ({})", s.quick_ok, human_bytes(s.bytes_ok)),
    }
    if s.missing > 0 {
        println!("  missing: {}", s.missing);
    }
    if s.size_mismatch > 0 {
        println!("  size_mismatch: {}", s.size_mismatch);
    }
    if s.header_invalid > 0 {
        println!("  header_invalid: {}", s.header_invalid);
    }
    if s.hash_mismatch > 0 {
        println!("  hash_mismatch: {}", s.hash_mismatch);
    }
    if s.index_mismatch > 0 {
        println!("  index_mismatch: {}", s.index_mismatch);
    }
    if s.io_error > 0 {
        println!("  io_error: {}", s.io_error);
    }
    if s.extra > 0 {
        println!(
            "  extra: {}（{}）",
            s.extra,
            if strict_extra {
                "严格模式下视为异常"
            } else {
                "仅提示，不触发重拷"
            }
        );
    }
    if s.files_to_transfer > 0 {
        println!(
            "  需重新拷贝: {} 个文件，共 {}",
            s.files_to_transfer,
            human_bytes(s.bytes_to_transfer)
        );
        for f in &report.files {
            if f.status.is_problem() {
                println!(
                    "    [{}] {} {}",
                    f.status.as_str(),
                    f.path,
                    if f.reasons.is_empty() {
                        String::new()
                    } else {
                        format!("- {}", f.reasons.join("; "))
                    }
                );
            }
        }
    }
}
