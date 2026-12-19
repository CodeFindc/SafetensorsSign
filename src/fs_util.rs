use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::{AppError, AppResult};
use crate::hashing::{copy_and_hash, HashAlgo, DEFAULT_IO_BUFFER_MB};

pub fn temp_path_for(target: &Path) -> PathBuf {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    parent.join(format!(".{fname}.stsign.tmp"))
}

pub fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> AppResult<()> {
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = temp_path_for(target);
    let mut file = File::create(&tmp)?;
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(AppError::Io(e));
    }
    fs::rename(&tmp, target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        AppError::Io(e)
    })
}

pub fn atomic_write_json<T: serde::Serialize>(target: &Path, value: &T) -> AppResult<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| AppError::io_msg(format!("序列化 JSON 失败: {e}")))?;
    bytes.push(b'\n');
    atomic_write_bytes(target, &bytes)?;
    Ok(bytes)
}

/// Returns available free bytes on the filesystem backing `path` (walking up to the nearest existing ancestor).
pub fn available_space_bytes(path: &Path) -> AppResult<u64> {
    let mut probe = path;
    while !probe.exists() {
        match probe.parent() {
            Some(p) if !p.as_os_str().is_empty() => probe = p,
            _ => {
                probe = Path::new(".");
                break;
            }
        }
    }
    fs4::available_space(probe).map_err(|e| {
        AppError::io_msg(format!("查询磁盘可用空间失败 ({}): {e}", probe.display()))
    })
}

/// Moves a file safely, falling back to stream copy+verify+remove if destination is on a different filesystem.
pub fn move_file_with_fallback(src: &Path, dst: &Path, expected_size: Option<u64>) -> AppResult<()> {
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(_) => {
            let tmp = temp_path_for(dst);
            let copy_res = (|| -> AppResult<()> {
                let mut r = File::open(src)?;
                let mut w = File::create(&tmp)?;
                let (written, src_hash) =
                    copy_and_hash(&mut r, &mut w, HashAlgo::Sha256, DEFAULT_IO_BUFFER_MB * 1024 * 1024, |_| {})?;
                w.sync_all()?;
                drop(w);
                if let Some(exp) = expected_size {
                    if written != exp {
                        return Err(AppError::io_msg(format!(
                            "备份复制大小不符 ({}): 期望 {exp}, 实际 {written}",
                            src.display()
                        )));
                    }
                }
                let (_, dst_hash) = crate::hashing::hash_file(
                    &tmp,
                    HashAlgo::Sha256,
                    DEFAULT_IO_BUFFER_MB * 1024 * 1024,
                    |_| {},
                )?;
                if src_hash != dst_hash {
                    return Err(AppError::io_msg(format!(
                        "备份文件校验失败 ({})",
                        dst.display()
                    )));
                }
                fs::rename(&tmp, dst)?;
                fs::remove_file(src)?;
                Ok(())
            })();
            if copy_res.is_err() {
                let _ = fs::remove_file(&tmp);
            }
            copy_res
        }
    }
}

pub fn human_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let b = bytes as f64;
    if b >= TIB {
        format!("{:.2} TiB", b / TIB)
    } else if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.2} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats `std::time::SystemTime` as ISO-8601 / RFC-3339 UTC string without needing an external time crate.
pub fn now_rfc3339_utc() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    unix_secs_to_rfc3339(secs)
}

pub fn unix_secs_to_rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let hour = tod / 3600;
    let min = (tod % 3600) / 60;
    let sec = tod % 60;

    // Howard Hinnant's civil_from_days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3339_formatting_matches_known_timestamps() {
        assert_eq!(unix_secs_to_rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(unix_secs_to_rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn human_bytes_scales_properly() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1024), "1.00 KiB");
        assert_eq!(human_bytes(5 * 1024 * 1024 * 1024), "5.00 GiB");
    }
}
