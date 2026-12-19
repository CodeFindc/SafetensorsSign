use std::fs;
use std::path::Path;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{AppError, AppResult};
use crate::hashing::{constant_time_eq_hex, is_valid_hex_digest, sha256_bytes, HashAlgo};
use crate::paths::{check_path_collisions, normalize_and_validate_rel_path};
use crate::safetensors::{IndexCheckSummary, SafetensorsInfo};
use crate::signing::{verify_file_signature, verify_self_checksum};

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub manifest_id: String,
    pub created_at: String,
    pub tool_version: String,
    pub model_name: String,
    pub algorithm: HashAlgo,
    pub total_files: usize,
    pub total_bytes: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub include_patterns: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude_patterns: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub index_summaries: Vec<IndexCheckSummary>,
    pub files: Vec<ManifestFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestFile {
    pub path: String,
    pub size: u64,
    pub hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtime_unix: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtime_unix_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safetensors: Option<SafetensorsInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyMode {
    Full,
    Quick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "snake_case")]
pub enum FileStatus {
    Ok,
    QuickOk,
    Missing,
    SizeMismatch,
    HeaderInvalid,
    HashMismatch,
    IndexMismatch,
    IoError,
    Extra,
}

impl FileStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            FileStatus::Ok => "ok",
            FileStatus::QuickOk => "quick_ok",
            FileStatus::Missing => "missing",
            FileStatus::SizeMismatch => "size_mismatch",
            FileStatus::HeaderInvalid => "header_invalid",
            FileStatus::HashMismatch => "hash_mismatch",
            FileStatus::IndexMismatch => "index_mismatch",
            FileStatus::IoError => "io_error",
            FileStatus::Extra => "extra",
        }
    }

    pub fn needs_transfer(&self) -> bool {
        matches!(
            self,
            FileStatus::Missing
                | FileStatus::SizeMismatch
                | FileStatus::HeaderInvalid
                | FileStatus::HashMismatch
                | FileStatus::IndexMismatch
                | FileStatus::IoError
        )
    }

    pub fn is_problem(&self) -> bool {
        self.needs_transfer()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyFileEntry {
    pub path: String,
    pub status: FileStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VerifySummary {
    pub ok: usize,
    pub quick_ok: usize,
    pub missing: usize,
    pub size_mismatch: usize,
    pub header_invalid: usize,
    pub hash_mismatch: usize,
    pub index_mismatch: usize,
    pub io_error: usize,
    pub extra: usize,
    pub bytes_ok: u64,
    pub bytes_to_transfer: u64,
    pub files_to_transfer: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub schema_version: u32,
    pub report_id: String,
    pub created_at: String,
    pub tool_version: String,
    pub manifest_id: String,
    pub source_manifest_sha256: String,
    pub algorithm: HashAlgo,
    pub verify_mode: VerifyMode,
    pub target_dir: String,
    pub summary: VerifySummary,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub index_summaries: Vec<IndexCheckSummary>,
    pub files: Vec<VerifyFileEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchManifest {
    pub schema_version: u32,
    pub patch_id: String,
    pub created_at: String,
    pub tool_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_manifest_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_report_id: Option<String>,
    pub algorithm: HashAlgo,
    pub total_files: usize,
    pub total_bytes: u64,
    pub files: Vec<PatchFileEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchFileEntry {
    pub path: String,
    pub size: u64,
    pub hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safetensors_valid: Option<bool>,
}

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// Deterministic content-derived manifest ID independent of JSON whitespace or filesystem path.
pub fn compute_manifest_id(algo: HashAlgo, files: &[ManifestFile]) -> String {
    let mut sorted: Vec<&ManifestFile> = files.iter().collect();
    sorted.sort_by(|a, b| a.path.cmp(&b.path));

    let mut hasher = Sha256::new();
    update_len_prefixed(&mut hasher, b"stsign-manifest-id-v1");
    update_len_prefixed(&mut hasher, algo.to_string().as_bytes());
    hasher.update((sorted.len() as u64).to_le_bytes());
    for f in sorted {
        update_len_prefixed(&mut hasher, f.path.as_bytes());
        hasher.update(f.size.to_le_bytes());
        update_len_prefixed(&mut hasher, f.hash.to_ascii_lowercase().as_bytes());
    }
    hex::encode(hasher.finalize())
}

pub fn compute_patch_id(
    base_manifest_id: Option<&str>,
    algo: HashAlgo,
    files: &[PatchFileEntry],
) -> String {
    let mut sorted: Vec<&PatchFileEntry> = files.iter().collect();
    sorted.sort_by(|a, b| a.path.cmp(&b.path));

    let mut hasher = Sha256::new();
    update_len_prefixed(&mut hasher, b"stsign-patch-id-v1");
    update_len_prefixed(&mut hasher, base_manifest_id.unwrap_or("").as_bytes());
    update_len_prefixed(&mut hasher, algo.to_string().as_bytes());
    hasher.update((sorted.len() as u64).to_le_bytes());
    for f in sorted {
        update_len_prefixed(&mut hasher, f.path.as_bytes());
        hasher.update(f.size.to_le_bytes());
        update_len_prefixed(&mut hasher, f.hash.to_ascii_lowercase().as_bytes());
    }
    hex::encode(hasher.finalize())
}

pub fn compute_report_id(manifest_id: &str, mode: VerifyMode, files: &[VerifyFileEntry]) -> String {
    let mut hasher = Sha256::new();
    update_len_prefixed(&mut hasher, b"stsign-report-id-v1");
    update_len_prefixed(&mut hasher, manifest_id.as_bytes());
    let mode_str = match mode {
        VerifyMode::Full => "full",
        VerifyMode::Quick => "quick",
    };
    update_len_prefixed(&mut hasher, mode_str.as_bytes());
    hasher.update((files.len() as u64).to_le_bytes());
    for f in files {
        update_len_prefixed(&mut hasher, f.path.as_bytes());
        update_len_prefixed(&mut hasher, f.status.as_str().as_bytes());
    }
    hex::encode(hasher.finalize())
}

pub fn load_manifest(
    path: &Path,
    verify_key: Option<&Path>,
    require_self_checksum: bool,
    require_sig: bool,
) -> AppResult<(Manifest, String)> {
    let raw = fs::read(path).map_err(|e| {
        AppError::io_msg(format!("读取清单文件 {} 失败: {e}", path.display()))
    })?;
    let raw_sha256 = sha256_bytes(&raw);

    verify_self_checksum(path, &raw, require_self_checksum)?;
    verify_file_signature(path, &raw, verify_key, None, require_sig)?;

    let mut manifest: Manifest = serde_json::from_slice(&raw)
        .map_err(|e| AppError::trust(format!("解析清单 JSON 失败 ({}): {e}", path.display())))?;

    if manifest.schema_version != SCHEMA_VERSION {
        return Err(AppError::trust(format!(
            "不支持的清单 schema_version: {}（当前支持 {}）",
            manifest.schema_version, SCHEMA_VERSION
        )));
    }

    let mut total_bytes: u64 = 0;
    for f in &mut manifest.files {
        f.path = normalize_and_validate_rel_path(&f.path)?;
        f.hash = f.hash.to_ascii_lowercase();
        if !is_valid_hex_digest(&f.hash, manifest.algorithm) {
            return Err(AppError::trust(format!(
                "清单中文件 '{}' 的 {} 哈希格式无效: '{}'",
                f.path, manifest.algorithm, f.hash
            )));
        }
        total_bytes = total_bytes
            .checked_add(f.size)
            .ok_or_else(|| AppError::trust("清单文件总字节数溢出"))?;
    }
    check_path_collisions(manifest.files.iter().map(|f| f.path.as_str()))?;

    if manifest.total_files != manifest.files.len() {
        return Err(AppError::trust(format!(
            "清单 total_files ({}) 与 files 数量 ({}) 不一致",
            manifest.total_files,
            manifest.files.len()
        )));
    }
    if manifest.total_bytes != total_bytes {
        return Err(AppError::trust(format!(
            "清单 total_bytes ({}) 与文件大小总和 ({total_bytes}) 不一致",
            manifest.total_bytes
        )));
    }

    let recomputed_id = compute_manifest_id(manifest.algorithm, &manifest.files);
    if !constant_time_eq_hex(&manifest.manifest_id, &recomputed_id) {
        return Err(AppError::trust(format!(
            "清单 manifest_id 与文件列表内容不一致（疑似被手工篡改）: 记录={}, 实际={recomputed_id}",
            manifest.manifest_id
        )));
    }

    Ok((manifest, raw_sha256))
}

pub fn load_verify_report(path: &Path) -> AppResult<VerifyReport> {
    let raw = fs::read(path).map_err(|e| {
        AppError::io_msg(format!("读取校验报告 {} 失败: {e}", path.display()))
    })?;
    let mut report: VerifyReport = serde_json::from_slice(&raw)
        .map_err(|e| AppError::trust(format!("解析校验报告失败 ({}): {e}", path.display())))?;

    if report.schema_version != SCHEMA_VERSION {
        return Err(AppError::trust(format!(
            "不支持的校验报告 schema_version: {}",
            report.schema_version
        )));
    }

    for entry in &mut report.files {
        entry.path = normalize_and_validate_rel_path(&entry.path)?;
        if let Some(h) = &mut entry.expected_hash {
            *h = h.to_ascii_lowercase();
            if !is_valid_hex_digest(h, report.algorithm) {
                return Err(AppError::trust(format!(
                    "校验报告中 '{}' 的 expected_hash 格式无效",
                    entry.path
                )));
            }
        }
        if let Some(h) = &mut entry.actual_hash {
            *h = h.to_ascii_lowercase();
            if !is_valid_hex_digest(h, report.algorithm) {
                return Err(AppError::trust(format!(
                    "校验报告中 '{}' 的 actual_hash 格式无效",
                    entry.path
                )));
            }
        }
    }
    check_path_collisions(report.files.iter().map(|f| f.path.as_str()))?;

    let recomputed_report_id =
        compute_report_id(&report.manifest_id, report.verify_mode, &report.files);
    if !constant_time_eq_hex(&report.report_id, &recomputed_report_id) {
        return Err(AppError::trust(format!(
            "校验报告 report_id 与内容不一致（疑似损坏或篡改）: 记录={}, 实际={recomputed_report_id}",
            report.report_id
        )));
    }

    Ok(report)
}

pub fn load_patch_manifest(
    path: &Path,
    verify_key: Option<&Path>,
    require_self_checksum: bool,
    require_sig: bool,
) -> AppResult<PatchManifest> {
    let raw = fs::read(path).map_err(|e| {
        AppError::io_msg(format!("读取补丁清单 {} 失败: {e}", path.display()))
    })?;

    verify_self_checksum(path, &raw, require_self_checksum)?;
    verify_file_signature(path, &raw, verify_key, None, require_sig)?;

    let mut patch: PatchManifest = serde_json::from_slice(&raw)
        .map_err(|e| AppError::trust(format!("解析补丁清单失败 ({}): {e}", path.display())))?;

    if patch.schema_version != SCHEMA_VERSION {
        return Err(AppError::trust(format!(
            "不支持的补丁清单 schema_version: {}",
            patch.schema_version
        )));
    }

    let mut total_bytes: u64 = 0;
    for f in &mut patch.files {
        f.path = normalize_and_validate_rel_path(&f.path)?;
        f.hash = f.hash.to_ascii_lowercase();
        if !is_valid_hex_digest(&f.hash, patch.algorithm) {
            return Err(AppError::trust(format!(
                "补丁清单中文件 '{}' 的 {} 哈希格式无效: '{}'",
                f.path, patch.algorithm, f.hash
            )));
        }
        total_bytes = total_bytes
            .checked_add(f.size)
            .ok_or_else(|| AppError::trust("补丁清单文件总字节数溢出"))?;
    }
    check_path_collisions(patch.files.iter().map(|f| f.path.as_str()))?;

    if patch.total_files != patch.files.len() {
        return Err(AppError::trust(format!(
            "补丁清单 total_files ({}) 与 files 数量 ({}) 不一致",
            patch.total_files,
            patch.files.len()
        )));
    }
    if patch.total_bytes != total_bytes {
        return Err(AppError::trust(format!(
            "补丁清单 total_bytes ({}) 与文件大小总和 ({total_bytes}) 不一致",
            patch.total_bytes
        )));
    }

    let recomputed_id = compute_patch_id(
        patch.base_manifest_id.as_deref(),
        patch.algorithm,
        &patch.files,
    );
    if !constant_time_eq_hex(&patch.patch_id, &recomputed_id) {
        return Err(AppError::trust(format!(
            "补丁 patch_id 与内容不一致（疑似篡改）: 记录={}, 实际={recomputed_id}",
            patch.patch_id
        )));
    }

    Ok(patch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_id_is_order_independent_and_sensitive() {
        let a = ManifestFile {
            path: "a.safetensors".into(),
            size: 10,
            hash: "aa".into(),
            mtime_unix: None,
            mtime_unix_ns: None,
            safetensors: None,
        };
        let b = ManifestFile {
            path: "b.safetensors".into(),
            size: 20,
            hash: "bb".into(),
            mtime_unix: None,
            mtime_unix_ns: None,
            safetensors: None,
        };
        let id1 = compute_manifest_id(HashAlgo::Sha256, &[a.clone(), b.clone()]);
        let id2 = compute_manifest_id(HashAlgo::Sha256, &[b, a.clone()]);
        assert_eq!(id1, id2);

        let id3 = compute_manifest_id(HashAlgo::Blake3, &[a]);
        assert_ne!(id1, id3);
    }
}
