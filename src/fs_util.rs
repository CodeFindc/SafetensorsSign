use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{AppError, AppResult};
use crate::hashing::{copy_and_hash, HashAlgo};

pub const DEFAULT_IO_BUFFER_MB: usize = 8;
pub const MAX_IO_BUFFER_MB: usize = 1024;
pub const MAX_HEADER_MB_LIMIT: u64 = 4096;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn checked_buffer_bytes(buffer_mb: usize) -> AppResult<usize> {
    if buffer_mb == 0 || buffer_mb > MAX_IO_BUFFER_MB {
        return Err(AppError::cli(format!(
            "--buffer-mb 必须在 1..={MAX_IO_BUFFER_MB} 之间，当前为 {buffer_mb}"
        )));
    }
    buffer_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| AppError::cli("--buffer-mb 计算溢出"))
}

pub fn checked_max_header_bytes(max_header_mb: u64) -> AppResult<u64> {
    if max_header_mb == 0 || max_header_mb > MAX_HEADER_MB_LIMIT {
        return Err(AppError::cli(format!(
            "--max-header-mb 必须在 1..={MAX_HEADER_MB_LIMIT} 之间，当前为 {max_header_mb}"
        )));
    }
    max_header_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| AppError::cli("--max-header-mb 计算溢出"))
}

pub fn temp_path_for(target: &Path) -> PathBuf {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{fname}.{pid}.{seq}.stsign.tmp"))
}

/// Best-effort fsync of the parent directory after an atomic rename on Unix.
pub fn sync_parent_dir(path: &Path) {
    #[cfg(unix)]
    {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

pub fn create_new_temp_file(target: &Path, secret: bool) -> AppResult<(PathBuf, File)> {
    for _ in 0..16 {
        let tmp = temp_path_for(target);
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if secret {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = secret;
        match opts.open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(AppError::Io(e)),
        }
    }
    Err(AppError::io_msg(format!(
        "无法为 {} 创建唯一临时文件",
        target.display()
    )))
}

pub fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> AppResult<()> {
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let (tmp, mut file) = create_new_temp_file(target, false)?;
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
    })?;
    sync_parent_dir(target);
    Ok(())
}

pub fn atomic_write_json<T: serde::Serialize>(target: &Path, value: &T) -> AppResult<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| AppError::io_msg(format!("序列化 JSON 失败: {e}")))?;
    bytes.push(b'\n');
    atomic_write_bytes(target, &bytes)?;
    Ok(bytes)
}

fn nearest_existing_ancestor(path: &Path) -> PathBuf {
    let mut probe = path;
    while !probe.exists() {
        match probe.parent() {
            Some(p) if !p.as_os_str().is_empty() => probe = p,
            _ => return PathBuf::from("."),
        }
    }
    probe.to_path_buf()
}

/// Returns available free bytes on the filesystem backing `path` (walking up to the nearest existing ancestor).
pub fn available_space_bytes(path: &Path) -> AppResult<u64> {
    let probe = nearest_existing_ancestor(path);
    fs4::available_space(&probe).map_err(|e| {
        AppError::io_msg(format!("查询磁盘可用空间失败 ({}): {e}", probe.display()))
    })
}

/// Best-effort check whether two paths reside on the same filesystem.
/// Returns `None` if unknown (callers should treat `None` conservatively as same-filesystem for space planning).
pub fn same_filesystem(a: &Path, b: &Path) -> Option<bool> {
    let pa = nearest_existing_ancestor(a);
    let pb = nearest_existing_ancestor(b);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let ma = fs::metadata(&pa).ok()?;
        let mb = fs::metadata(&pb).ok()?;
        Some(ma.dev() == mb.dev())
    }
    #[cfg(windows)]
    {
        let ca = fs::canonicalize(&pa).ok()?;
        let cb = fs::canonicalize(&pb).ok()?;
        let pfx_a = ca.components().next()?;
        let pfx_b = cb.components().next()?;
        Some(
            pfx_a.as_os_str().to_string_lossy().to_ascii_lowercase()
                == pfx_b.as_os_str().to_string_lossy().to_ascii_lowercase(),
        )
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (pa, pb);
        None
    }
}

/// Simulates exact peak additional bytes needed on the target filesystem during incremental import.
/// Returns `(peak_target_bytes, total_old_backup_bytes)`.
pub fn compute_import_peak_space(
    ops: &[(u64, Option<u64>)], // (new_size, Some(old_size) for replace or None for add)
    backup_on_target_fs: bool,
) -> (u64, u64) {
    let mut cur: i128 = 0;
    let mut peak: i128 = 0;
    let mut total_old_backup: u64 = 0;

    for &(new_size, old_size_opt) in ops {
        cur += new_size as i128;
        if cur > peak {
            peak = cur;
        }
        if let Some(old_size) = old_size_opt {
            total_old_backup = total_old_backup.saturating_add(old_size);
            if !backup_on_target_fs {
                cur -= old_size as i128;
            }
        }
    }

    let peak_u64 = if peak <= 0 {
        0
    } else if peak > u64::MAX as i128 {
        u64::MAX
    } else {
        peak as u64
    };
    (peak_u64, total_old_backup)
}

fn is_cross_device_error(err: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(18) // EXDEV
    }
    #[cfg(windows)]
    {
        err.raw_os_error() == Some(17) // ERROR_NOT_SAME_DEVICE
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = err;
        false
    }
}

/// Moves a file safely, falling back to stream copy+verify+remove ONLY on cross-device rename errors.
pub fn move_file_with_fallback(
    src: &Path,
    dst: &Path,
    expected_size: Option<u64>,
    buf_size: usize,
) -> AppResult<()> {
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    match fs::rename(src, dst) {
        Ok(()) => {
            sync_parent_dir(dst);
            Ok(())
        }
        Err(rename_err) if is_cross_device_error(&rename_err) => {
            let (tmp, mut w) = create_new_temp_file(dst, false)?;
            let copy_res = (|| -> AppResult<()> {
                let mut r = File::open(src)?;
                let (written, src_hash) =
                    copy_and_hash(&mut r, &mut w, HashAlgo::Sha256, buf_size, |_| {})?;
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
                let (_, dst_hash) =
                    crate::hashing::hash_file(&tmp, HashAlgo::Sha256, buf_size, |_| {})?;
                if src_hash != dst_hash {
                    return Err(AppError::io_msg(format!(
                        "备份文件校验失败 ({})",
                        dst.display()
                    )));
                }
                fs::rename(&tmp, dst)?;
                sync_parent_dir(dst);
                fs::remove_file(src)?;
                sync_parent_dir(src);
                Ok(())
            })();
            if copy_res.is_err() {
                let _ = fs::remove_file(&tmp);
            }
            copy_res
        }
        Err(e) => Err(AppError::Io(e)),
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

    #[test]
    fn peak_space_handles_truncated_shards_and_same_fs_backup() {
        // 3 truncated shards: old = 1 MiB, new = 5 GiB each
        let mib = 1024 * 1024u64;
        let gib = 1024 * mib;
        let ops = vec![
            (5 * gib, Some(mib)),
            (5 * gib, Some(mib)),
            (5 * gib, Some(mib)),
        ];
        let (peak_no_bak, old_sum) = compute_import_peak_space(&ops, false);
        assert_eq!(peak_no_bak, 15 * gib - 2 * mib);
        assert_eq!(old_sum, 3 * mib);

        let (peak_same_fs_bak, old_sum_bak) = compute_import_peak_space(&ops, true);
        assert_eq!(peak_same_fs_bak, 15 * gib);
        assert_eq!(old_sum_bak, 3 * mib);
    }

    #[test]
    fn buffer_and_header_limit_checks() {
        assert!(checked_buffer_bytes(0).is_err());
        assert!(checked_buffer_bytes(MAX_IO_BUFFER_MB + 1).is_err());
        assert_eq!(checked_buffer_bytes(8).unwrap(), 8 * 1024 * 1024);

        assert!(checked_max_header_bytes(0).is_err());
        assert!(checked_max_header_bytes(MAX_HEADER_MB_LIMIT + 1).is_err());
        assert_eq!(checked_max_header_bytes(256).unwrap(), 256 * 1024 * 1024);
    }
}
