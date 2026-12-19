use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::UNIX_EPOCH;

use globset::{Glob, GlobSet, GlobSetBuilder};
use walkdir::WalkDir;

use crate::error::{AppError, AppResult};

pub const DEFAULT_EXCLUDES: &[&str] = &[
    ".git/**",
    "**/.git/**",
    ".cache/**",
    "**/.cache/**",
    "*.tmp",
    "*.part",
    "*.stsign.tmp",
    ".*.stsign.tmp",
    "stsign-manifest.json",
    "stsign-manifest.json.sha256",
    "stsign-manifest.json.sig",
    "patch-manifest.json",
    "patch-manifest.json.sha256",
    "patch-manifest.json.sig",
    "verify-report*.json",
    "bad-files*.txt",
    ".DS_Store",
    "Thumbs.db",
];

#[derive(Debug, Clone)]
pub struct DiscoveredFile {
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub size: u64,
    pub mtime_unix: Option<i64>,
    pub mtime_unix_ns: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct ScanResult {
    pub files: Vec<DiscoveredFile>,
    pub skipped_symlinks: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PathMatcher {
    include: Option<GlobSet>,
    exclude: GlobSet,
    include_patterns: Vec<String>,
    exclude_patterns: Vec<String>,
}

impl PathMatcher {
    pub fn new(
        use_default_excludes: bool,
        user_includes: &[String],
        user_excludes: &[String],
    ) -> AppResult<Self> {
        let mut inc_patterns = Vec::new();
        let include = if user_includes.is_empty() {
            None
        } else {
            let mut builder = GlobSetBuilder::new();
            for pat in user_includes {
                let norm = pat.replace('\\', "/");
                let glob = Glob::new(&norm)
                    .map_err(|e| AppError::cli(format!("无效的 include 模式 '{pat}': {e}")))?;
                builder.add(glob);
                inc_patterns.push(norm);
            }
            Some(
                builder
                    .build()
                    .map_err(|e| AppError::cli(format!("构建 include 规则失败: {e}")))?,
            )
        };

        let mut exc_patterns = Vec::new();
        let mut exc_builder = GlobSetBuilder::new();
        if use_default_excludes {
            for pat in DEFAULT_EXCLUDES {
                let glob = Glob::new(pat)
                    .map_err(|e| AppError::cli(format!("默认 exclude 模式无效 '{pat}': {e}")))?;
                exc_builder.add(glob);
                if !pat.contains('/') {
                    let sub_pat = format!("**/{pat}");
                    if let Ok(sub_glob) = Glob::new(&sub_pat) {
                        exc_builder.add(sub_glob);
                    }
                }
                exc_patterns.push((*pat).to_string());
            }
        }
        for pat in user_excludes {
            let norm = pat.replace('\\', "/");
            let glob = Glob::new(&norm)
                .map_err(|e| AppError::cli(format!("无效的 exclude 模式 '{pat}': {e}")))?;
            exc_builder.add(glob);
            if !norm.contains('/') {
                let sub_pat = format!("**/{norm}");
                if let Ok(sub_glob) = Glob::new(&sub_pat) {
                    exc_builder.add(sub_glob);
                }
            }
            exc_patterns.push(norm);
        }

        let exclude = exc_builder
            .build()
            .map_err(|e| AppError::cli(format!("构建 exclude 规则失败: {e}")))?;

        Ok(Self {
            include,
            exclude,
            include_patterns: inc_patterns,
            exclude_patterns: exc_patterns,
        })
    }

    pub fn is_included(&self, rel_posix: &str) -> bool {
        if self.exclude.is_match(rel_posix) {
            return false;
        }
        match &self.include {
            Some(inc) => inc.is_match(rel_posix),
            None => true,
        }
    }

    pub fn include_patterns(&self) -> &[String] {
        &self.include_patterns
    }

    pub fn exclude_patterns(&self) -> &[String] {
        &self.exclude_patterns
    }
}

fn is_windows_reserved_name(seg: &str) -> bool {
    let stem = seg.split('.').next().unwrap_or(seg);
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Strictly validates and returns a normalized POSIX relative path.
/// Rejects empty strings, backslashes, NUL/control chars, leading/trailing slashes,
/// Windows drive prefixes, `.`, `..`, empty segments, illegal Windows characters,
/// trailing spaces/dots on segments, and Windows reserved device names.
pub fn normalize_and_validate_rel_path(raw: &str) -> AppResult<String> {
    if raw.is_empty() {
        return Err(AppError::trust("路径为空"));
    }
    if raw.contains('\0') || raw.chars().any(|c| c.is_control()) {
        return Err(AppError::trust(format!("路径包含非法控制字符: {raw:?}")));
    }
    if raw.contains('\\') {
        return Err(AppError::trust(format!(
            "路径包含反斜杠，必须使用 POSIX '/' 分隔符: {raw}"
        )));
    }
    if raw.starts_with('/') || raw.ends_with('/') {
        return Err(AppError::trust(format!("路径不得以 '/' 开头或结尾: {raw}")));
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(AppError::trust(format!("路径不得包含盘符前缀: {raw}")));
    }

    let mut parts = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(AppError::trust(format!("检测到不安全或非规范相对路径: {raw}")));
        }
        if seg
            .chars()
            .any(|c| matches!(c, ':' | '<' | '>' | '"' | '|' | '?' | '*'))
        {
            return Err(AppError::trust(format!(
                "路径片段包含跨平台非法字符: {raw}"
            )));
        }
        if seg.ends_with(' ') || seg.ends_with('.') {
            return Err(AppError::trust(format!(
                "路径片段不得以空格或点号结尾（Windows 不兼容）: {raw}"
            )));
        }
        if is_windows_reserved_name(seg) {
            return Err(AppError::trust(format!(
                "路径片段使用了 Windows 保留设备名: {raw}"
            )));
        }
        parts.push(seg);
    }

    Ok(parts.join("/"))
}

/// Normalizes a user-supplied text list line (allows Windows `\` separators and trims whitespace).
pub fn normalize_user_list_path(raw: &str) -> AppResult<String> {
    let trimmed = raw.trim().trim_start_matches('\u{feff}');
    let replaced = trimmed.replace('\\', "/");
    let stripped = replaced.strip_prefix("./").unwrap_or(&replaced);
    normalize_and_validate_rel_path(stripped)
}

pub fn fs_rel_to_posix(root: &Path, full: &Path) -> AppResult<String> {
    let rel = full.strip_prefix(root).map_err(|_| {
        AppError::io_msg(format!(
            "文件 {} 不在根目录 {} 下",
            full.display(),
            root.display()
        ))
    })?;
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(s) => {
                let s = s.to_str().ok_or_else(|| {
                    AppError::io_msg(format!("路径包含非 UTF-8 字符: {}", full.display()))
                })?;
                parts.push(s);
            }
            _ => {
                return Err(AppError::trust(format!(
                    "拒绝非规范路径组件: {}",
                    full.display()
                )));
            }
        }
    }
    let joined = parts.join("/");
    normalize_and_validate_rel_path(&joined)
}

pub fn posix_to_fs_path(root: &Path, rel_posix: &str) -> AppResult<PathBuf> {
    let clean = normalize_and_validate_rel_path(rel_posix)?;
    let mut out = root.to_path_buf();
    for seg in clean.split('/') {
        out.push(seg);
    }
    Ok(out)
}

pub fn parent_posix_dir(rel_posix: &str) -> &str {
    match rel_posix.rfind('/') {
        Some(idx) => &rel_posix[..idx],
        None => "",
    }
}

pub fn join_posix(dir: &str, name: &str) -> AppResult<String> {
    let clean_name = normalize_and_validate_rel_path(name)?;
    if dir.is_empty() {
        Ok(clean_name)
    } else {
        let combined = format!("{dir}/{clean_name}");
        normalize_and_validate_rel_path(&combined)
    }
}

/// Resolves a path to an absolute normalized form by canonicalizing its deepest existing ancestor
/// and lexically appending the remaining suffix (works even if the target does not exist yet).
pub fn resolve_abs_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };

    // Lexical collapse of `.` and `..`
    let mut collapsed = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                collapsed.pop();
            }
            other => collapsed.push(other.as_os_str()),
        }
    }

    let mut suffix = Vec::new();
    let mut probe = collapsed.as_path();
    while !probe.exists() {
        if let Some(name) = probe.file_name() {
            suffix.push(name.to_os_string());
        } else {
            break;
        }
        match probe.parent() {
            Some(p) if !p.as_os_str().is_empty() => probe = p,
            _ => break,
        }
    }

    let mut base = fs::canonicalize(probe).unwrap_or_else(|_| probe.to_path_buf());
    for seg in suffix.into_iter().rev() {
        base.push(seg);
    }
    base
}

/// Returns true if two paths are identical or one is nested inside the other.
pub fn paths_overlap(a: &Path, b: &Path) -> bool {
    let ra = resolve_abs_path(a);
    let rb = resolve_abs_path(b);
    #[cfg(windows)]
    {
        let sa = ra.to_string_lossy().to_lowercase();
        let sb = rb.to_string_lossy().to_lowercase();
        let pa = Path::new(&sa);
        let pb = Path::new(&sb);
        pa == pb || pa.starts_with(pb) || pb.starts_with(pa)
    }
    #[cfg(not(windows))]
    {
        ra == rb || ra.starts_with(&rb) || rb.starts_with(&ra)
    }
}

/// Returns true if two file paths refer to the exact same path after resolution.
pub fn paths_equal(a: &Path, b: &Path) -> bool {
    let ra = resolve_abs_path(a);
    let rb = resolve_abs_path(b);
    #[cfg(windows)]
    {
        ra.to_string_lossy().to_lowercase() == rb.to_string_lossy().to_lowercase()
    }
    #[cfg(not(windows))]
    {
        ra == rb
    }
}

/// Rejects exact duplicate paths and ASCII/Unicode lowercase case collisions (for Windows/FAT safety).
pub fn check_path_collisions<'a>(paths: impl IntoIterator<Item = &'a str>) -> AppResult<()> {
    let mut exact = HashSet::new();
    let mut folded: HashMap<String, String> = HashMap::new();
    for p in paths {
        if !exact.insert(p) {
            return Err(AppError::trust(format!("清单中存在重复路径: {p}")));
        }
        let lower = p.to_lowercase();
        if let Some(prev) = folded.insert(lower, p.to_string()) {
            return Err(AppError::trust(format!(
                "检测到大小写冲突路径（在 Windows/FAT 文件系统上不安全）: '{prev}' 与 '{p}'"
            )));
        }
    }
    Ok(())
}

pub fn collect_files(
    root: &Path,
    matcher: &PathMatcher,
    follow_symlinks: bool,
    extra_exclude_abs: &BTreeSet<PathBuf>,
) -> AppResult<ScanResult> {
    if !root.exists() {
        return Err(AppError::io_msg(format!("目录不存在: {}", root.display())));
    }
    if !root.is_dir() {
        return Err(AppError::cli(format!("路径不是目录: {}", root.display())));
    }

    let canon_excludes: BTreeSet<PathBuf> = extra_exclude_abs
        .iter()
        .map(|p| resolve_abs_path(p))
        .collect();

    let mut files = Vec::new();
    let mut skipped_symlinks = Vec::new();

    let walker = WalkDir::new(root)
        .follow_links(follow_symlinks)
        .sort_by_file_name();

    for entry_res in walker {
        let entry = entry_res
            .map_err(|e| AppError::io_msg(format!("遍历目录 {} 失败: {e}", root.display())))?;
        if entry.depth() == 0 {
            continue;
        }

        let path = entry.path();
        let file_type = entry.file_type();

        if !follow_symlinks && file_type.is_symlink() {
            if let Ok(rel) = fs_rel_to_posix(root, path) {
                if matcher.is_included(&rel) {
                    skipped_symlinks.push(rel);
                }
            }
            continue;
        }

        if file_type.is_dir() {
            continue;
        }

        if follow_symlinks {
            let meta = fs::metadata(path).map_err(|e| {
                AppError::io_msg(format!("读取符号链接目标元数据失败 {}: {e}", path.display()))
            })?;
            if !meta.is_file() {
                continue;
            }
        } else if !file_type.is_file() {
            continue;
        }

        let rel_posix = fs_rel_to_posix(root, path)?;
        if !matcher.is_included(&rel_posix) {
            continue;
        }

        let resolved_entry = resolve_abs_path(path);
        if canon_excludes.contains(&resolved_entry) || extra_exclude_abs.contains(path) {
            continue;
        }

        let meta = entry.metadata().map_err(|e| {
            AppError::io_msg(format!("读取文件元数据失败 {}: {e}", path.display()))
        })?;
        let modified = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        let mtime_unix = modified.and_then(|d| i64::try_from(d.as_secs()).ok());
        let mtime_unix_ns = modified.and_then(|d| u64::try_from(d.as_nanos()).ok());

        files.push(DiscoveredFile {
            rel_path: rel_posix,
            abs_path: path.to_path_buf(),
            size: meta.len(),
            mtime_unix,
            mtime_unix_ns,
        });
    }

    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    check_path_collisions(files.iter().map(|f| f.rel_path.as_str()))?;

    Ok(ScanResult {
        files,
        skipped_symlinks,
    })
}

pub fn sidecar_exclude_set(paths: &[PathBuf]) -> BTreeSet<PathBuf> {
    let mut set = BTreeSet::new();
    for p in paths {
        set.insert(p.clone());
        set.insert(resolve_abs_path(p));
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn valid_and_invalid_rel_paths() {
        assert_eq!(
            normalize_and_validate_rel_path("model-00001-of-00064.safetensors").unwrap(),
            "model-00001-of-00064.safetensors"
        );
        assert_eq!(
            normalize_and_validate_rel_path("sub/dir/config.json").unwrap(),
            "sub/dir/config.json"
        );
        for bad in [
            "",
            "/etc/passwd",
            "a/b/",
            "../evil",
            "a/../b",
            "./a",
            "a//b",
            "a\\b",
            "C:/windows/win.ini",
            "c:foo",
            "a\0b",
            "foo:bar",
            "CON",
            "sub/nul.txt",
            "sub/COM1.safetensors",
            "bad<name>.json",
            "trailing_dot.",
            "trailing_space ",
        ] {
            assert!(
                normalize_and_validate_rel_path(bad).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn user_list_path_normalizes_separators() {
        assert_eq!(
            normalize_user_list_path("  ./sub\\model-01.safetensors \r\n").unwrap(),
            "sub/model-01.safetensors"
        );
    }

    #[test]
    fn detects_case_and_duplicate_collisions() {
        assert!(check_path_collisions(["a.safetensors", "b.safetensors"]).is_ok());
        assert!(check_path_collisions(["a.safetensors", "a.safetensors"]).is_err());
        assert!(check_path_collisions(["Model.safetensors", "model.safetensors"]).is_err());
    }

    #[test]
    fn path_matcher_defaults_and_includes() {
        let m = PathMatcher::new(true, &[], &[]).unwrap();
        assert!(m.is_included("model-00001.safetensors"));
        assert!(!m.is_included("model-00001.safetensors.stsign.tmp"));
        assert!(!m.is_included(".model-00001.1234.1.stsign.tmp"));
        assert!(!m.is_included(".cache/huggingface/foo"));
        assert!(!m.is_included("nested/.cache/huggingface/foo"));
        assert!(!m.is_included("nested/.git/config"));
        assert!(!m.is_included("stsign-manifest.json"));
        assert!(!m.is_included("verify-report-2026.json"));
        assert!(!m.is_included("sub/Thumbs.db"));

        let inc = PathMatcher::new(true, &["*.safetensors".into()], &[]).unwrap();
        assert!(inc.is_included("a.safetensors"));
        assert!(!inc.is_included("config.json"));
    }

    #[test]
    fn detects_overlapping_directories() {
        let tmp = tempdir().unwrap();
        let a = tmp.path().join("model");
        let b = a.join("patch_inside");
        let c = tmp.path().join("model_other");
        fs::create_dir_all(&a).unwrap();
        assert!(paths_overlap(&a, &a));
        assert!(paths_overlap(&a, &b));
        assert!(paths_overlap(&b, &a));
        assert!(!paths_overlap(&a, &c));
    }
}
