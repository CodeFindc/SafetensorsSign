use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::error::{AppError, AppResult};
use crate::fs_util::{atomic_write_bytes, create_new_temp_file, sync_parent_dir};
use crate::hashing::{constant_time_eq_hex, sha256_bytes};
use crate::paths::paths_equal;

const SECRET_PREFIX: &str = "stsign-ed25519-secret-v1:";
const PUBLIC_PREFIX: &str = "stsign-ed25519-public-v1:";
const SIG_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignatureFile {
    pub schema_version: u32,
    pub algorithm: String,
    pub target_file: String,
    pub target_sha256: String,
    pub key_fingerprint: String,
    pub signature_hex: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfChecksumStatus {
    Verified,
    MissingOptional,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignatureStatus {
    Verified,
    MissingOptional,
}

pub fn checksum_sidecar_path(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(".sha256");
    PathBuf::from(os)
}

pub fn signature_sidecar_path(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(".sig");
    PathBuf::from(os)
}

pub fn public_key_fingerprint(pk_bytes: &[u8; 32]) -> String {
    sha256_bytes(pk_bytes)[..16].to_string()
}

pub fn keygen(priv_path: &Path, pub_path: &Path, force: bool) -> AppResult<String> {
    if paths_equal(priv_path, pub_path) {
        return Err(AppError::cli("私钥路径与公钥路径不能相同"));
    }
    if !force {
        if priv_path.exists() {
            return Err(AppError::cli(format!(
                "私钥文件已存在: {}（如需覆盖请加 --force）",
                priv_path.display()
            )));
        }
        if pub_path.exists() {
            return Err(AppError::cli(format!(
                "公钥文件已存在: {}（如需覆盖请加 --force）",
                pub_path.display()
            )));
        }
    }

    let mut seed = Zeroizing::new([0u8; 32]);
    getrandom::fill(seed.as_mut())
        .map_err(|e| AppError::io_msg(format!("生成随机密钥种子失败: {e}")))?;
    let signing_key = SigningKey::from_bytes(&seed);
    let verifying_key = signing_key.verifying_key();
    let fingerprint = public_key_fingerprint(&verifying_key.to_bytes());

    let priv_hex = Zeroizing::new(hex::encode(*seed));
    let priv_content = Zeroizing::new(format!("{SECRET_PREFIX}{}\n", priv_hex.as_str()));
    let pub_content = format!(
        "{PUBLIC_PREFIX}{}\n",
        hex::encode(verifying_key.to_bytes())
    );

    if let Some(parent) = priv_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    if let Some(parent) = pub_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }

    write_secret_file(priv_path, priv_content.as_bytes())?;
    atomic_write_bytes(pub_path, pub_content.as_bytes())?;

    Ok(fingerprint)
}

fn write_secret_file(path: &Path, bytes: &[u8]) -> AppResult<()> {
    let (tmp, mut f) = create_new_temp_file(path, true)?;
    let res = (|| -> std::io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    drop(f);
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(AppError::Io(e));
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        AppError::Io(e)
    })?;
    sync_parent_dir(path);
    Ok(())
}

fn load_signing_key(priv_path: &Path) -> AppResult<SigningKey> {
    let text = Zeroizing::new(fs::read_to_string(priv_path).map_err(|e| {
        AppError::io_msg(format!("读取私钥文件 {} 失败: {e}", priv_path.display()))
    })?);
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .ok_or_else(|| AppError::trust("私钥文件为空"))?;
    let hex_part = line
        .strip_prefix(SECRET_PREFIX)
        .ok_or_else(|| AppError::trust("私钥格式无效（可能误传入了公钥文件或其他格式）"))?;
    let raw = Zeroizing::new(
        hex::decode(hex_part).map_err(|e| AppError::trust(format!("私钥 hex 解码失败: {e}")))?,
    );
    let bytes: Zeroizing<[u8; 32]> = Zeroizing::new(
        raw.as_slice()
            .try_into()
            .map_err(|_| AppError::trust("私钥长度必须为 32 字节"))?,
    );
    Ok(SigningKey::from_bytes(&bytes))
}

fn load_verifying_key(pub_path: &Path) -> AppResult<VerifyingKey> {
    let text = fs::read_to_string(pub_path).map_err(|e| {
        AppError::io_msg(format!("读取公钥文件 {} 失败: {e}", pub_path.display()))
    })?;
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .ok_or_else(|| AppError::trust("公钥文件为空"))?;
    let hex_part = line
        .strip_prefix(PUBLIC_PREFIX)
        .ok_or_else(|| AppError::trust("公钥格式无效（请确认传入的是 .pub 公钥而非私钥）"))?;
    let raw = hex::decode(hex_part)
        .map_err(|e| AppError::trust(format!("公钥 hex 解码失败: {e}")))?;
    let bytes: [u8; 32] = raw
        .try_into()
        .map_err(|_| AppError::trust("公钥长度必须为 32 字节"))?;
    VerifyingKey::from_bytes(&bytes)
        .map_err(|e| AppError::trust(format!("公钥曲线校验失败: {e}")))
}

pub fn write_self_checksum(target_path: &Path, raw_bytes: &[u8]) -> AppResult<PathBuf> {
    let sidecar = checksum_sidecar_path(target_path);
    let fname = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| AppError::cli("无法获取目标清单文件名"))?;
    let digest = sha256_bytes(raw_bytes);
    let line = format!("{digest}  {fname}\n");
    atomic_write_bytes(&sidecar, line.as_bytes())?;
    Ok(sidecar)
}

pub fn verify_self_checksum(
    target_path: &Path,
    raw_bytes: &[u8],
    required: bool,
) -> AppResult<SelfChecksumStatus> {
    let sidecar = checksum_sidecar_path(target_path);
    if !sidecar.exists() {
        if required {
            return Err(AppError::trust(format!(
                "缺少清单自校验文件: {}",
                sidecar.display()
            )));
        }
        return Ok(SelfChecksumStatus::MissingOptional);
    }

    let content = fs::read_to_string(&sidecar).map_err(|e| {
        AppError::trust(format!("读取自校验文件 {} 失败: {e}", sidecar.display()))
    })?;
    let stripped = content.strip_prefix('\u{feff}').unwrap_or(&content);
    let line = stripped
        .lines()
        .map(str::trim_end)
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| AppError::trust(format!("自校验文件为空: {}", sidecar.display())))?;

    let expected_hex = if let Some((h, _)) = line.split_once("  ") {
        h.trim()
    } else if let Some((h, _)) = line.split_once(" *") {
        h.trim()
    } else {
        line.split_whitespace().next().unwrap_or("")
    };

    if expected_hex.len() != 64 || !expected_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(AppError::trust(format!(
            "自校验文件 SHA-256 格式无效: {}",
            sidecar.display()
        )));
    }

    let actual_hex = sha256_bytes(raw_bytes);
    if !constant_time_eq_hex(expected_hex, &actual_hex) {
        return Err(AppError::trust(format!(
            "清单自校验失败 ({}): 期望 {expected_hex}, 实际 {actual_hex}",
            target_path.display()
        )));
    }

    Ok(SelfChecksumStatus::Verified)
}

pub fn sign_file_bytes(
    target_path: &Path,
    raw_bytes: &[u8],
    priv_key_path: &Path,
) -> AppResult<PathBuf> {
    let signing_key = load_signing_key(priv_key_path)?;
    let verifying_key = signing_key.verifying_key();
    let fingerprint = public_key_fingerprint(&verifying_key.to_bytes());
    let sig = signing_key.sign(raw_bytes);
    let fname = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("manifest.json")
        .to_string();

    let sig_file = SignatureFile {
        schema_version: SIG_SCHEMA_VERSION,
        algorithm: "ed25519".to_string(),
        target_file: fname,
        target_sha256: sha256_bytes(raw_bytes),
        key_fingerprint: fingerprint,
        signature_hex: hex::encode(sig.to_bytes()),
    };

    let out_path = signature_sidecar_path(target_path);
    let json = serde_json::to_vec_pretty(&sig_file)
        .map_err(|e| AppError::io_msg(format!("序列化签名文件失败: {e}")))?;
    atomic_write_bytes(&out_path, &json)?;
    Ok(out_path)
}

pub fn verify_file_signature(
    target_path: &Path,
    raw_bytes: &[u8],
    pub_key_path: Option<&Path>,
    sig_path_override: Option<&Path>,
    required: bool,
) -> AppResult<SignatureStatus> {
    let sig_path = sig_path_override
        .map(PathBuf::from)
        .unwrap_or_else(|| signature_sidecar_path(target_path));

    let Some(pub_path) = pub_key_path else {
        if required {
            return Err(AppError::trust("已要求强制验签，但未提供 --verify-key 公钥"));
        }
        return Ok(SignatureStatus::MissingOptional);
    };

    if !sig_path.exists() {
        return Err(AppError::trust(format!(
            "缺少签名文件: {}",
            sig_path.display()
        )));
    }

    let verifying_key = load_verifying_key(pub_path)?;
    let expected_fp = public_key_fingerprint(&verifying_key.to_bytes());

    let sig_raw = fs::read(&sig_path)
        .map_err(|e| AppError::trust(format!("读取签名文件 {} 失败: {e}", sig_path.display())))?;
    let sig_file: SignatureFile = serde_json::from_slice(&sig_raw)
        .map_err(|e| AppError::trust(format!("解析签名文件 {} 失败: {e}", sig_path.display())))?;

    if sig_file.schema_version != SIG_SCHEMA_VERSION {
        return Err(AppError::trust(format!(
            "不支持的签名文件版本: {}",
            sig_file.schema_version
        )));
    }
    if sig_file.algorithm != "ed25519" {
        return Err(AppError::trust(format!(
            "不支持的签名算法: {}",
            sig_file.algorithm
        )));
    }
    if sig_file.key_fingerprint != expected_fp {
        return Err(AppError::trust(format!(
            "签名公钥指纹不匹配: 签名使用 {}, 当前公钥为 {expected_fp}",
            sig_file.key_fingerprint
        )));
    }

    let actual_sha = sha256_bytes(raw_bytes);
    if !constant_time_eq_hex(&sig_file.target_sha256, &actual_sha) {
        return Err(AppError::trust(format!(
            "清单内容已被修改（SHA-256 与签名记录不符）: {}",
            target_path.display()
        )));
    }

    let sig_bytes = hex::decode(&sig_file.signature_hex)
        .map_err(|e| AppError::trust(format!("签名 hex 解码失败: {e}")))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| AppError::trust("Ed25519 签名长度必须为 64 字节"))?;
    let sig = Signature::from_bytes(&sig_arr);

    verifying_key
        .verify_strict(raw_bytes, &sig)
        .map_err(|_| AppError::trust(format!("Ed25519 签名校验失败: {}", target_path.display())))?;

    Ok(SignatureStatus::Verified)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn keygen_sign_and_tamper_detection() {
        let dir = tempdir().unwrap();
        let priv_key = dir.path().join("id.key");
        let pub_key = dir.path().join("id.pub");
        // Reject identical private/public path
        assert!(keygen(&priv_key, &priv_key, false).is_err());

        let fp = keygen(&priv_key, &pub_key, false).unwrap();
        assert_eq!(fp.len(), 16);

        let manifest = dir.path().join("stsign-manifest.json");
        let payload = br#"{"schema_version":1,"files":[]}"#;
        fs::write(&manifest, payload).unwrap();

        write_self_checksum(&manifest, payload).unwrap();
        sign_file_bytes(&manifest, payload, &priv_key).unwrap();

        assert_eq!(
            verify_self_checksum(&manifest, payload, true).unwrap(),
            SelfChecksumStatus::Verified
        );
        assert_eq!(
            verify_file_signature(&manifest, payload, Some(&pub_key), None, true).unwrap(),
            SignatureStatus::Verified
        );

        // Self-checksum handles UTF-8 BOM
        let sha_path = checksum_sidecar_path(&manifest);
        let with_bom = format!("\u{feff}{}", fs::read_to_string(&sha_path).unwrap());
        fs::write(&sha_path, with_bom).unwrap();
        assert_eq!(
            verify_self_checksum(&manifest, payload, true).unwrap(),
            SelfChecksumStatus::Verified
        );

        let mut tampered = payload.to_vec();
        tampered[1] = b' ';
        assert!(verify_self_checksum(&manifest, &tampered, true).is_err());
        assert!(verify_file_signature(&manifest, &tampered, Some(&pub_key), None, true).is_err());

        // Passing private key as verify key must fail
        assert!(verify_file_signature(&manifest, payload, Some(&priv_key), None, true).is_err());
    }
}
