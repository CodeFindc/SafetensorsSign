use std::collections::{BTreeSet, HashMap};

use rayon::prelude::*;
use serde::Serialize;

use crate::cli::CheckArgs;
use crate::error::{AppError, AppResult};
use crate::fs_util::{atomic_write_json, checked_max_header_bytes};
use crate::paths::{collect_files, sidecar_exclude_set, PathMatcher};
use crate::safetensors::{
    inspect_safetensors_file, is_index_file, is_safetensors_file, validate_index_file,
    IndexCheckSummary, SafetensorsInfo, SafetensorsInspection,
};

#[derive(Debug, Serialize)]
struct CheckReport {
    schema_version: u32,
    dir: String,
    total_files: usize,
    safetensors_checked: usize,
    invalid_safetensors: usize,
    index_checked: usize,
    invalid_indexes: usize,
    warnings_count: usize,
    shards: Vec<ShardCheckEntry>,
    indexes: Vec<IndexCheckSummary>,
}

#[derive(Debug, Serialize)]
struct ShardCheckEntry {
    path: String,
    size: u64,
    #[serde(flatten)]
    info: SafetensorsInfo,
}

pub fn run(args: CheckArgs, quiet: bool) -> AppResult<()> {
    let max_header = checked_max_header_bytes(args.io.max_header_mb)?;

    let matcher = PathMatcher::new(
        !args.filter.no_default_excludes,
        &args.filter.include,
        &args.filter.exclude,
    )?;

    let mut sidecars = Vec::new();
    if let Some(p) = &args.report {
        sidecars.push(p.clone());
    }
    if let Some(p) = &args.bad_list {
        sidecars.push(p.clone());
    }
    let exclude_set = sidecar_exclude_set(&sidecars);
    let scan = collect_files(&args.dir, &matcher, args.filter.follow_symlinks, &exclude_set)?;

    if !scan.skipped_symlinks.is_empty() && !quiet {
        eprintln!(
            "提示: 已跳过 {} 个符号链接（如需跟随请加 --follow-symlinks）",
            scan.skipped_symlinks.len()
        );
    }

    let jobs = args.io.jobs.unwrap_or_else(crate::progress::default_jobs).max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .map_err(|e| AppError::io_msg(format!("初始化线程池失败: {e}")))?;

    let st_files: Vec<_> = scan
        .files
        .iter()
        .filter(|f| is_safetensors_file(&f.rel_path))
        .collect();

    let inspections: Vec<(String, u64, SafetensorsInspection)> = pool.install(|| {
        st_files
            .par_iter()
            .map(|f| {
                let insp =
                    inspect_safetensors_file(&f.abs_path, f.size, max_header, args.io.strict_dtypes);
                (f.rel_path.clone(), f.size, insp)
            })
            .collect()
    });

    let mut shard_map: HashMap<String, SafetensorsInspection> = HashMap::new();
    let mut shards_report = Vec::new();
    let mut bad_paths = BTreeSet::new();
    let mut invalid_shards = 0usize;
    let mut warnings_count = 0usize;

    for (rel, size, insp) in inspections {
        if !insp.info.valid {
            invalid_shards += 1;
            bad_paths.insert(rel.clone());
            eprintln!("[损坏] {rel}: {}", insp.info.errors.join("; "));
        }
        if !insp.info.warnings.is_empty() {
            warnings_count += insp.info.warnings.len();
            if !quiet {
                for w in &insp.info.warnings {
                    eprintln!("[警告] {rel}: {w}");
                }
            }
        }
        shards_report.push(ShardCheckEntry {
            path: rel.clone(),
            size,
            info: insp.info.clone(),
        });
        shard_map.insert(rel, insp);
    }

    let all_files: BTreeSet<String> = scan.files.iter().map(|f| f.rel_path.clone()).collect();
    let mut indexes = Vec::new();
    let mut invalid_indexes = 0usize;

    if !args.skip_index {
        for f in &scan.files {
            if is_index_file(&f.rel_path) {
                let summary = validate_index_file(&args.dir, &f.rel_path, &shard_map, &all_files);
                if !summary.valid {
                    invalid_indexes += 1;
                    for s in &summary.bad_shards {
                        bad_paths.insert(s.clone());
                    }
                    if summary.bad_shards.is_empty() || !summary.index_errors.is_empty() {
                        bad_paths.insert(summary.path.clone());
                    }
                    eprintln!("[索引异常] {}: {}", summary.path, summary.errors.join("; "));
                }
                if !summary.warnings.is_empty() {
                    warnings_count += summary.warnings.len();
                    if !quiet {
                        for w in &summary.warnings {
                            eprintln!("[索引警告] {}: {w}", summary.path);
                        }
                    }
                }
                indexes.push(summary);
            }
        }
    }

    let report = CheckReport {
        schema_version: crate::manifest::SCHEMA_VERSION,
        dir: args.dir.display().to_string(),
        total_files: scan.files.len(),
        safetensors_checked: shards_report.len(),
        invalid_safetensors: invalid_shards,
        index_checked: indexes.len(),
        invalid_indexes,
        warnings_count,
        shards: shards_report,
        indexes,
    };

    if let Some(report_path) = &args.report {
        atomic_write_json(report_path, &report)?;
        if !quiet {
            println!("已写入结构检查报告: {}", report_path.display());
        }
    }

    if let Some(list_path) = &args.bad_list {
        let content: String = bad_paths.iter().map(|p| format!("{p}\n")).collect();
        crate::fs_util::atomic_write_bytes(list_path, content.as_bytes())?;
        if !quiet {
            println!("已写入异常文件列表: {}", list_path.display());
        }
    }

    if !quiet {
        println!(
            "结构检查完成: 扫描 {} 个文件, safetensors {} 个 (异常 {}), index {} 个 (异常 {}), 警告 {}",
            report.total_files,
            report.safetensors_checked,
            report.invalid_safetensors,
            report.index_checked,
            report.invalid_indexes,
            report.warnings_count
        );
    }

    if invalid_shards > 0 || invalid_indexes > 0 {
        return Err(AppError::mismatch(format!(
            "发现结构异常: {invalid_shards} 个 safetensors 分片损坏, {invalid_indexes} 个 index 索引异常"
        )));
    }

    Ok(())
}
