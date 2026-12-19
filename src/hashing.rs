use std::fmt;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::AppResult;
use crate::fs_util::atomic_write_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum HashAlgo {
    Sha256,
    Blake3,
}

impl fmt::Display for HashAlgo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HashAlgo::Sha256 => write!(f, "sha256"),
            HashAlgo::Blake3 => write!(f, "blake3"),
        }
    }
}

impl FromStr for HashAlgo {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sha256" => Ok(HashAlgo::Sha256),
            "blake3" => Ok(HashAlgo::Blake3),
            other => Err(format!("不支持的哈希算法: {other}（支持 sha256 / blake3）")),
        }
    }
}

pub enum StreamHasher {
    Sha256(Sha256),
    Blake3(Box<blake3::Hasher>),
}

impl StreamHasher {
    pub fn new(algo: HashAlgo) -> Self {
        match algo {
            HashAlgo::Sha256 => StreamHasher::Sha256(Sha256::new()),
            HashAlgo::Blake3 => StreamHasher::Blake3(Box::new(blake3::Hasher::new())),
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        match self {
            StreamHasher::Sha256(h) => h.update(data),
            StreamHasher::Blake3(h) => {
                h.update(data);
            }
        }
    }

    pub fn finalize_hex(self) -> String {
        match self {
            StreamHasher::Sha256(h) => hex::encode(h.finalize()),
            StreamHasher::Blake3(h) => h.finalize().to_hex().to_string(),
        }
    }
}

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize())
}

#[cfg(test)]
pub fn hash_bytes(algo: HashAlgo, data: &[u8]) -> String {
    let mut h = StreamHasher::new(algo);
    h.update(data);
    h.finalize_hex()
}

pub fn is_valid_hex_digest(s: &str, algo: HashAlgo) -> bool {
    let expected_len = match algo {
        HashAlgo::Sha256 | HashAlgo::Blake3 => 64,
    };
    s.len() == expected_len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn hash_file(
    path: &Path,
    algo: HashAlgo,
    buf_size: usize,
    mut on_bytes: impl FnMut(u64),
) -> io::Result<(u64, String)> {
    let mut file = File::open(path)?;
    let buf_len = buf_size.max(64 * 1024);
    let mut buf = vec![0u8; buf_len];
    let mut hasher = StreamHasher::new(algo);
    let mut total: u64 = 0;

    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
        on_bytes(n as u64);
    }

    Ok((total, hasher.finalize_hex()))
}

pub fn copy_and_hash<R: Read, W: Write>(
    src: &mut R,
    dst: &mut W,
    algo: HashAlgo,
    buf_size: usize,
    mut on_bytes: impl FnMut(u64),
) -> io::Result<(u64, String)> {
    let buf_len = buf_size.max(64 * 1024);
    let mut buf = vec![0u8; buf_len];
    let mut hasher = StreamHasher::new(algo);
    let mut total: u64 = 0;

    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
        on_bytes(n as u64);
    }

    Ok((total, hasher.finalize_hex()))
}

pub fn constant_time_eq_hex(a: &str, b: &str) -> bool {
    let ab = a.trim().to_ascii_lowercase();
    let bb = b.trim().to_ascii_lowercase();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in ab.bytes().zip(bb.bytes()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Writes standard `sha256sum`-compatible file (`<hex>  <path>\n`, LF endings, no BOM).
pub fn write_sha256sums(path: &Path, entries: &[(String, String)]) -> AppResult<()> {
    let mut content = String::new();
    for (rel_path, digest) in entries {
        content.push_str(&digest.to_ascii_lowercase());
        content.push_str("  ");
        content.push_str(rel_path);
        content.push('\n');
    }
    atomic_write_bytes(path, content.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_bytes(b"hello world"),
            "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        );
        assert_eq!(
            hash_bytes(HashAlgo::Sha256, b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn blake3_known_vector() {
        assert_eq!(
            hash_bytes(HashAlgo::Blake3, b""),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
    }

    #[test]
    fn hex_digest_validation() {
        assert!(is_valid_hex_digest(
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            HashAlgo::Sha256
        ));
        assert!(!is_valid_hex_digest("abcd", HashAlgo::Sha256));
        assert!(!is_valid_hex_digest(
            "z3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            HashAlgo::Blake3
        ));
    }

    #[test]
    fn copy_and_hash_matches_direct_hash() {
        let data = vec![42u8; 300_000];
        let mut src = Cursor::new(&data);
        let mut dst = Vec::new();
        let mut seen = 0u64;
        let (n, digest) =
            copy_and_hash(&mut src, &mut dst, HashAlgo::Sha256, 65536, |b| seen += b).unwrap();
        assert_eq!(n, data.len() as u64);
        assert_eq!(seen, data.len() as u64);
        assert_eq!(dst, data);
        assert_eq!(digest, sha256_bytes(&data));
    }
}
