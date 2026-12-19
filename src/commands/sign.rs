use std::collections::{BTreeSet, HashMap};

use rayon::prelude::*;

use crate::cli::SignArgs;
use crate::error::{AppError, AppResult};
use crate::fs_util::{atomic_write_json, human_bytes, now_rfc3339_utc};
use crate::hashing::{hash_file, write_sha256sums, HashAlgo};
use crate::manifest::{compute_manifest_id, load_manifest, Manifest, ManifestFile, SCHEMA_VERSION};
use crate::paths::{collect_files, sidecar_exclude_set, PathMatcher};
use crate::progress::{default_jobs, TransferProgress};
use crate::safetensors::{
    inspect_safetensors_file, is_index_file, is_safetensors_file, validate_index_file,
    SafetensorsInspection,
};
use crate::signing::{
    checksum_sidecar_path, sign_file_bytes, signature_sidecar_path, write_self_checksum,
};

pub fn run(args: SignArgs, quiet: bool) -> AppResult<()> {
    if args.sha256sums.is_some() && args.algo != HashAlgo::Sha256 {
        return Err(AppError::cli(
            "--sha256sums 仅支持 --algo sha256 模式",
        ));
    }

    let out_path = args
        .out
        .clone()
        .unwrap_or_else(|| args.dir.join("stsign-manifest.json"));

    let mut sidecars = vec![
        out_path.clone(),
        checksum_sidecar_path(&out_path),
        signature_sidecar_path(&out_path),
    ];
    if let Some(sums) = &args.sha256sums {
        sidecars.push(sums.clone());
    }
    let exclude_set = sidecar_exclude_set(&sidecars);

    let matcher = PathMatcher::new(
        !args.filter.no_default_excludes,
        &args.filter.include,
        &args.filter.exclude,
    )?;
    let scan = collect_files(&args.dir, &matcher, args.filter.follow_symlinks, &exclude_set)?;

    if !scan.skipped_symlinks.is_empty() && !quiet {
        eprintln!(
            "提示: 已跳过 {} 个符号链接（如需跟随请加 --follow-symlinks）",
            scan.skipped_symlinks.len()
        );
    }

    // Optional reuse cache from an older manifest
    let reuse_map: HashMap<String, ManifestFile> = match &args.reuse_unchanged {
        Some(old_path) => {
            let (old_manifest, _) = load_manifest(old_path, None, false, false)?;
            if old_manifest.algorithm != args.algo {
                if !quiet {
                    eprintln!(
                        "提示: 旧清单算法 ({}) 与当前算法 ({}) 不同，将全部重新计算哈希",
                        old_manifest.algorithm, args.algo
                    );
                }
                HashMap::new()
            } else {
                old_manifest
                    .files
                    .into_iter()
                    .map(|f| (f.path.clone(), f))
                    .collect()
            }
        }
        None => HashMap::new(),
    };

    let jobs = args.io.jobs.unwrap_or_else(default_jobs).max(1);
    let buf_size = args.io.buffer_mb.max(1) * 1024 * 1024;
    let max_header = args.io.max_header_mb.saturating_mul(1024 * 1024);
    let total_bytes: u64 = scan.files.iter().map(|f| f.size).sum();

    let progress = TransferProgress::new(total_bytes, scan.files.len(), "Signing", quiet);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .map_err(|e| AppError::io_msg(format!("初始化线程池失败: {e}")))?;

    let results: Vec<AppResult<(ManifestFile, Option<SafetensorsInspection>, bool)>> = pool
        .install(|| {
            scan.files
                .par_iter()
                .map(|f| {
                    let inspection = if is_safetensors_file(&f.rel_path) {
                        Some(inspect_safetensors_file(
                            &f.abs_path,
                            f.size,
                            max_header,
                            args.io.strict_dtypes,
                        ))
                    } else {
                        None
                    };

                    // Check if we can safely reuse prior hash
                    let mut reused = false;
                    let hash = if let Some(prev) = reuse_map.get(&f.rel_path) {
                        let mtime_match =
                            prev.mtime_unix.is_some() && prev.mtime_unix == f.mtime_unix;
                        let header_match = match (&inspection, &prev.safetensors) {
                            (Some(cur), Some(old_st)) => {
                                !cur.info.header_sha256.is_empty()
                                    && cur.info.header_sha256 == old_st.header_sha256
                            }
                            (None, None) => true,
                            _ => false,
                        };
                        if prev.size == f.size && mtime_match && header_match {
                            reused = true;
                            progress.inc(f.size);
                            prev.hash.clone()
                        } else {
                            let (read_bytes, h) =
                                hash_file(&f.abs_path, args.algo, buf_size, |n| progress.inc(n))?;
                            if read_bytes != f.size {
                                return Err(AppError::io_msg(format!(
                                    "文件在哈希期间大小发生变化: {} (扫描时 {}, 读取时 {read_bytes})",
                                    f.rel_path, f.size
                                )));
                            }
                            h
                        }
                    } else {
                        let (read_bytes, h) =
                            hash_file(&f.abs_path, args.algo, buf_size, |n| progress.inc(n))?;
                        if read_bytes != f.size {
                            return Err(AppError::io_msg(format!(
                                "文件在哈希期间大小发生变化: {} (扫描时 {}, 读取时 {read_bytes})",
                                f.rel_path, f.size
                            )));
                        }
                        h
                    };

                    let entry = ManifestFile {
                        path: f.rel_path.clone(),
                        size: f.size,
                        hash,
                        mtime_unix: f.mtime_unix,
                        safetensors: inspection.as_ref().map(|i| i.info.clone()),
                    };
                    Ok((entry, inspection, reused))
                })
                .collect()
        });

    progress.finish("done");

    let mut manifest_files = Vec::with_capacity(results.len());
    let mut shard_inspections: HashMap<String, SafetensorsInspection> = HashMap::new();
    let mut invalid_shards = Vec::new();
    let mut reused_count = 0usize;

    for r in results {
        let (entry, insp, reused) = r?;
        if reused {
            reused_count += 1;
        }
        if let Some(i) = insp {
            if !i.info.valid {
                invalid_shards.push(format!("{}: {}", entry.path, i.info.errors.join("; ")));
            }
            if !i.info.warnings.is_empty() && !quiet {
                for w in &i.info.warnings {
                    eprintln!("[警告] {}: {w}", entry.path);
                }
            }
            shard_inspections.insert(entry.path.clone(), i);
        }
        manifest_files.push(entry);
    }
    manifest_files.sort_by(|a, b| a.path.cmp(&b.path));

    let all_files: BTreeSet<String> = manifest_files.iter().map(|f| f.path.clone()).collect();
    let mut index_summaries = Vec::new();
    let mut invalid_indexes = Vec::new();
    for f in &manifest_files {
        if is_index_file(&f.path) {
            let summary = validate_index_file(&args.dir, &f.path, &shard_inspections, &all_files);
            if !summary.valid {
                invalid_indexes.push(format!("{}: {}", summary.path, summary.errors.join("; ")));
            }
            if !summary.warnings.is_empty() && !quiet {
                for w in &summary.warnings {
                    eprintln!("[索引警告] {}: {w}", summary.path);
                }
            }
            index_summaries.push(summary);
        }
    }

    if (!invalid_shards.is_empty() || !invalid_indexes.is_empty()) && !args.allow_invalid {
        for msg in &invalid_shards {
            eprintln!("[源端分片损坏] {msg}");
        }
        for msg in &invalid_indexes {
            eprintln!("[源端索引异常] {msg}");
        }
        return Err(AppError::mismatch(format!(
            "源目录存在 {} 个损坏分片与 {} 个异常索引，已拒绝签出（如确需记录请加 --allow-invalid）",
            invalid_shards.len(),
            invalid_indexes.len()
        )));
    }

    let model_name = args.model_name.clone().unwrap_or_else(|| {
        args.dir
            .canonicalize()
            .unwrap_or_else(|_| args.dir.clone())
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string()
    });

    let manifest_id = compute_manifest_id(args.algo, &manifest_files);
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        manifest_id: manifest_id.clone(),
        created_at: now_rfc3339_utc(),
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        model_name,
        algorithm: args.algo,
        total_files: manifest_files.len(),
        total_bytes,
        include_patterns: matcher.include_patterns().to_vec(),
        exclude_patterns: matcher.exclude_patterns().to_vec(),
        index_summaries,
        files: manifest_files,
    };

    let raw_bytes = atomic_write_json(&out_path, &manifest)?;
    let sha_path = write_self_checksum(&out_path, &raw_bytes)?;

    let sig_path = match &args.sign_key {
        Some(priv_key) => Some(sign_file_bytes(&out_path, &raw_bytes, priv_key)?),
        None => None,
    };

    if let Some(sums_path) = &args.sha256sums {
        let pairs: Vec<(String, String)> = manifest
            .files
            .iter()
            .map(|f| (f.path.clone(), f.hash.clone()))
            .collect();
        write_sha256sums(sums_path, &pairs)?;
    }

    if !quiet {
        println!("清单生成成功:");
        println!("  清单文件: {}", out_path.display());
        println!("  自校验文件: {}", sha_path.display());
        if let Some(sp) = sig_path {
            println!("  签名文件: {}", sp.display());
        }
        if let Some(sums) = &args.sha256sums {
            println!("  SHA256SUMS: {}", sums.display());
        }
        println!("  manifest_id: {manifest_id}");
        println!(
            "  算法: {} | 文件数: {} | 总大小: {} ({} bytes){}",
            args.algo,
            manifest.total_files,
            human_bytes(manifest.total_bytes),
            manifest.total_bytes,
            if reused_count > 0 {
                format!(" | 复用历史哈希: {reused_count}")
            } else {
                String::new()
            }
        );
    }

    Ok(())
}
