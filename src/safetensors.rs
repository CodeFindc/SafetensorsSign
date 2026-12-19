use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::hashing::sha256_bytes;
use crate::paths::{join_posix, parent_posix_dir};

#[cfg(test)]
pub const DEFAULT_MAX_HEADER_SIZE: u64 = 256 * 1024 * 1024; // 256 MiB

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafetensorsInfo {
    pub header_len: u64,
    pub header_sha256: String,
    pub tensor_count: usize,
    pub data_bytes: u64,
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SafetensorsInspection {
    pub info: SafetensorsInfo,
    pub tensor_names: HashSet<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexCheckSummary {
    pub path: String,
    pub referenced_shards: usize,
    pub referenced_tensors: usize,
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
    /// Errors inherent to the index file itself (parse failure, invalid weight_map,
    /// non-string entries, illegal shard paths).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub index_errors: Vec<String>,
    /// Shards that exist and have valid safetensors headers yet miss tensor keys
    /// declared in this index file.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_tensor_shards: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bad_shards: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unreferenced_shards: Vec<String>,
}

pub fn is_safetensors_file(rel_posix: &str) -> bool {
    rel_posix.to_ascii_lowercase().ends_with(".safetensors")
}

pub fn is_index_file(rel_posix: &str) -> bool {
    rel_posix
        .to_ascii_lowercase()
        .ends_with(".safetensors.index.json")
}

/// Returns exact byte width for known byte-aligned safetensors dtypes.
fn known_byte_dtype_size(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => Some(1),
        "I16" | "U16" | "F16" | "BF16" => Some(2),
        "I32" | "U32" | "F32" => Some(4),
        "I64" | "U64" | "F64" | "C64" => Some(8),
        _ => None,
    }
}

pub fn inspect_safetensors_file(
    path: &Path,
    file_size: u64,
    max_header_size: u64,
    strict_dtypes: bool,
) -> SafetensorsInspection {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut tensor_names = HashSet::new();

    if file_size < 8 {
        errors.push(format!(
            "文件过小（{file_size} B < 8 B），缺少 safetensors header 长度字段"
        ));
        return SafetensorsInspection {
            info: SafetensorsInfo {
                header_len: 0,
                header_sha256: String::new(),
                tensor_count: 0,
                data_bytes: 0,
                valid: false,
                errors,
                warnings,
            },
            tensor_names,
        };
    }

    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            errors.push(format!("打开文件失败: {e}"));
            return SafetensorsInspection {
                info: SafetensorsInfo {
                    header_len: 0,
                    header_sha256: String::new(),
                    tensor_count: 0,
                    data_bytes: 0,
                    valid: false,
                    errors,
                    warnings,
                },
                tensor_names,
            };
        }
    };

    let mut len_buf = [0u8; 8];
    if let Err(e) = file.read_exact(&mut len_buf) {
        errors.push(format!("读取 8 字节 header 长度失败: {e}"));
        return SafetensorsInspection {
            info: SafetensorsInfo {
                header_len: 0,
                header_sha256: String::new(),
                tensor_count: 0,
                data_bytes: 0,
                valid: false,
                errors,
                warnings,
            },
            tensor_names,
        };
    }

    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 {
        errors.push("header 长度为 0，非合法 JSON 对象".to_string());
    } else if header_len > max_header_size {
        errors.push(format!(
            "header 长度 {header_len} 超过上限 {max_header_size}（疑似文件头损坏）"
        ));
    } else if !matches!(8u64.checked_add(header_len), Some(end) if end <= file_size) {
        errors.push(format!(
            "header 声明范围 (8 + {header_len}) 超过文件实际大小 {file_size}（疑似截断或头损坏）"
        ));
    }

    let header_len_usize = match usize::try_from(header_len) {
        Ok(v) => v,
        Err(_) => {
            errors.push(format!(
                "header 长度 {header_len} 超过当前平台可分配内存上限"
            ));
            0
        }
    };

    if !errors.is_empty() {
        return SafetensorsInspection {
            info: SafetensorsInfo {
                header_len,
                header_sha256: String::new(),
                tensor_count: 0,
                data_bytes: file_size.saturating_sub(8),
                valid: false,
                errors,
                warnings,
            },
            tensor_names,
        };
    }

    let data_bytes = file_size - 8 - header_len;
    let mut header_bytes = vec![0u8; header_len_usize];
    if let Err(e) = file.read_exact(&mut header_bytes) {
        errors.push(format!("读取 header 内容失败: {e}"));
        return SafetensorsInspection {
            info: SafetensorsInfo {
                header_len,
                header_sha256: String::new(),
                tensor_count: 0,
                data_bytes,
                valid: false,
                errors,
                warnings,
            },
            tensor_names,
        };
    }

    let header_sha256 = sha256_bytes(&header_bytes);

    let header_str = match std::str::from_utf8(&header_bytes) {
        Ok(s) => s,
        Err(e) => {
            errors.push(format!("header 不是合法 UTF-8: {e}"));
            return SafetensorsInspection {
                info: SafetensorsInfo {
                    header_len,
                    header_sha256,
                    tensor_count: 0,
                    data_bytes,
                    valid: false,
                    errors,
                    warnings,
                },
                tensor_names,
            };
        }
    };

    let parsed: Value = match serde_json::from_str(header_str) {
        Ok(v) => v,
        Err(e) => {
            errors.push(format!("header JSON 解析失败: {e}"));
            return SafetensorsInspection {
                info: SafetensorsInfo {
                    header_len,
                    header_sha256,
                    tensor_count: 0,
                    data_bytes,
                    valid: false,
                    errors,
                    warnings,
                },
                tensor_names,
            };
        }
    };

    let Some(obj) = parsed.as_object() else {
        errors.push("header JSON 顶层必须为对象".to_string());
        return SafetensorsInspection {
            info: SafetensorsInfo {
                header_len,
                header_sha256,
                tensor_count: 0,
                data_bytes,
                valid: false,
                errors,
                warnings,
            },
            tensor_names,
        };
    };

    let mut intervals: Vec<(u64, u64, String)> = Vec::new();
    let mut unknown_dtypes_warned: HashSet<String> = HashSet::new();

    for (name, val) in obj {
        if name == "__metadata__" {
            match val.as_object() {
                Some(meta) => {
                    for (mk, mv) in meta {
                        if !mv.is_string() {
                            warnings.push(format!("__metadata__.{mk} 的值不是字符串类型"));
                        }
                    }
                }
                None => warnings.push("__metadata__ 不是 JSON 对象".to_string()),
            }
            continue;
        }

        tensor_names.insert(name.clone());

        let Some(t_obj) = val.as_object() else {
            errors.push(format!("tensor '{name}' 元数据不是对象"));
            continue;
        };

        let dtype = match t_obj.get("dtype").and_then(Value::as_str) {
            Some(d) if !d.is_empty() => d,
            _ => {
                errors.push(format!("tensor '{name}' 缺少有效的 dtype 字段"));
                continue;
            }
        };

        let Some(shape_arr) = t_obj.get("shape").and_then(Value::as_array) else {
            errors.push(format!("tensor '{name}' 缺少有效的 shape 数组"));
            continue;
        };

        let mut elem_count: u64 = 1;
        let mut shape_ok = true;
        for dim_val in shape_arr {
            match dim_val.as_u64() {
                Some(d) => match elem_count.checked_mul(d) {
                    Some(prod) => elem_count = prod,
                    None => {
                        errors.push(format!("tensor '{name}' shape 元素乘积溢出"));
                        shape_ok = false;
                        break;
                    }
                },
                None => {
                    errors.push(format!("tensor '{name}' shape 包含非非负整数维度"));
                    shape_ok = false;
                    break;
                }
            }
        }
        if !shape_ok {
            continue;
        }

        let Some(offsets_arr) = t_obj.get("data_offsets").and_then(Value::as_array) else {
            errors.push(format!("tensor '{name}' 缺少有效的 data_offsets 数组"));
            continue;
        };
        if offsets_arr.len() != 2 {
            errors.push(format!(
                "tensor '{name}' data_offsets 长度必须为 2，实际 {}",
                offsets_arr.len()
            ));
            continue;
        }
        let (Some(start), Some(end)) = (offsets_arr[0].as_u64(), offsets_arr[1].as_u64()) else {
            errors.push(format!("tensor '{name}' data_offsets 必须为非负整数"));
            continue;
        };
        if start > end {
            errors.push(format!(
                "tensor '{name}' data_offsets 非法: start ({start}) > end ({end})"
            ));
            continue;
        }
        if end > data_bytes {
            errors.push(format!(
                "tensor '{name}' 数据偏移越界: end ({end}) > data_bytes ({data_bytes})（疑似文件截断）"
            ));
            continue;
        }

        let span = end - start;
        if let Some(unit_bytes) = known_byte_dtype_size(dtype) {
            match elem_count.checked_mul(unit_bytes) {
                Some(expected_bytes) => {
                    if span != expected_bytes {
                        errors.push(format!(
                            "tensor '{name}' 字节长度不符: offset span={span}, {dtype}*{elem_count}={expected_bytes}"
                        ));
                    }
                }
                None => {
                    errors.push(format!("tensor '{name}' 字节长度计算溢出"));
                }
            }
        } else if strict_dtypes {
            errors.push(format!(
                "tensor '{name}' 使用未知或未严格定义的 dtype '{dtype}'（--strict-dtypes 已开启）"
            ));
        } else if unknown_dtypes_warned.insert(dtype.to_string()) {
            warnings.push(format!(
                "遇到未内置校验字节宽度的量化/扩展 dtype '{dtype}'（已跳过严格字节乘积校验，仍校验偏移边界与重叠）"
            ));
        }

        intervals.push((start, end, name.clone()));
    }

    intervals.sort_by_key(|(s, e, _)| (*s, *e));
    let mut cursor: u64 = 0;
    for (start, end, name) in &intervals {
        if *start < cursor {
            errors.push(format!(
                "tensor '{name}' 数据区间重叠: start ({start}) < prev_end ({cursor})"
            ));
        } else if *start > cursor {
            errors.push(format!(
                "tensor '{name}' 前存在未覆盖数据空洞: prev_end ({cursor}) .. start ({start})"
            ));
        }
        if *end > cursor {
            cursor = *end;
        }
    }
    if cursor != data_bytes {
        errors.push(format!(
            "数据区总长度与 tensor 偏移末尾不符: covered={cursor}, file_data_bytes={data_bytes}"
        ));
    }

    SafetensorsInspection {
        info: SafetensorsInfo {
            header_len,
            header_sha256,
            tensor_count: tensor_names.len(),
            data_bytes,
            valid: errors.is_empty(),
            errors,
            warnings,
        },
        tensor_names,
    }
}

pub fn validate_index_file(
    root: &Path,
    index_rel: &str,
    shard_inspections: &HashMap<String, SafetensorsInspection>,
    all_files: &BTreeSet<String>,
) -> IndexCheckSummary {
    let mut errors = Vec::new();
    let mut index_errors = Vec::new();
    let mut warnings = Vec::new();
    let mut bad_shards_set = BTreeSet::new();
    let mut missing_tensor_shards_set = BTreeSet::new();
    let mut referenced_shards_set = BTreeSet::new();
    let mut uninspected_warned = HashSet::new();

    let full_path = match crate::paths::posix_to_fs_path(root, index_rel) {
        Ok(p) => p,
        Err(e) => {
            let msg = format!("索引文件路径非法: {e}");
            return IndexCheckSummary {
                path: index_rel.to_string(),
                referenced_shards: 0,
                referenced_tensors: 0,
                valid: false,
                errors: vec![msg.clone()],
                index_errors: vec![msg],
                missing_tensor_shards: Vec::new(),
                warnings,
                bad_shards: Vec::new(),
                unreferenced_shards: Vec::new(),
            };
        }
    };

    let raw = match fs::read(&full_path) {
        Ok(b) => b,
        Err(e) => {
            let msg = format!("读取索引文件失败: {e}");
            return IndexCheckSummary {
                path: index_rel.to_string(),
                referenced_shards: 0,
                referenced_tensors: 0,
                valid: false,
                errors: vec![msg.clone()],
                index_errors: vec![msg],
                missing_tensor_shards: Vec::new(),
                warnings,
                bad_shards: Vec::new(),
                unreferenced_shards: Vec::new(),
            };
        }
    };

    let parsed: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            let msg = format!("索引文件 JSON 解析失败: {e}");
            return IndexCheckSummary {
                path: index_rel.to_string(),
                referenced_shards: 0,
                referenced_tensors: 0,
                valid: false,
                errors: vec![msg.clone()],
                index_errors: vec![msg],
                missing_tensor_shards: Vec::new(),
                warnings,
                bad_shards: Vec::new(),
                unreferenced_shards: Vec::new(),
            };
        }
    };

    let Some(weight_map) = parsed.get("weight_map").and_then(Value::as_object) else {
        let msg = "索引文件缺少有效的 weight_map 对象".to_string();
        return IndexCheckSummary {
            path: index_rel.to_string(),
            referenced_shards: 0,
            referenced_tensors: 0,
            valid: false,
            errors: vec![msg.clone()],
            index_errors: vec![msg],
            missing_tensor_shards: Vec::new(),
            warnings,
            bad_shards: Vec::new(),
            unreferenced_shards: Vec::new(),
        };
    };

    let base_dir = parent_posix_dir(index_rel);
    let mut missing_tensor_count: HashMap<String, usize> = HashMap::new();

    for (tensor_name, shard_val) in weight_map {
        let Some(shard_name) = shard_val.as_str() else {
            let msg = format!("weight_map 中 tensor '{tensor_name}' 的分片名不是字符串");
            index_errors.push(msg.clone());
            errors.push(msg);
            continue;
        };

        let shard_rel = match join_posix(base_dir, shard_name) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!("weight_map 引用了非法分片路径 '{shard_name}': {e}");
                index_errors.push(msg.clone());
                errors.push(msg);
                continue;
            }
        };

        referenced_shards_set.insert(shard_rel.clone());

        if !all_files.contains(&shard_rel) {
            bad_shards_set.insert(shard_rel.clone());
            continue;
        }

        match shard_inspections.get(&shard_rel) {
            Some(insp) => {
                if !insp.info.valid {
                    bad_shards_set.insert(shard_rel.clone());
                } else if !insp.tensor_names.contains(tensor_name) {
                    *missing_tensor_count.entry(shard_rel.clone()).or_insert(0) += 1;
                    bad_shards_set.insert(shard_rel.clone());
                    missing_tensor_shards_set.insert(shard_rel.clone());
                }
            }
            None => {
                if uninspected_warned.insert(shard_rel.clone()) {
                    warnings.push(format!(
                        "未能获取分片 '{shard_rel}' 的 safetensors 结构信息，跳过 tensor 键校验"
                    ));
                }
            }
        }
    }

    for shard_rel in &bad_shards_set {
        if !all_files.contains(shard_rel) {
            errors.push(format!("索引引用的分片缺失: {shard_rel}"));
        } else if let Some(insp) = shard_inspections.get(shard_rel) {
            if !insp.info.valid {
                errors.push(format!("索引引用的分片结构损坏: {shard_rel}"));
            }
        }
    }

    let mut missing_sorted: Vec<_> = missing_tensor_count.into_iter().collect();
    missing_sorted.sort_by(|a, b| a.0.cmp(&b.0));
    for (shard_rel, cnt) in missing_sorted {
        errors.push(format!(
            "分片 '{shard_rel}' 缺少索引声明的 {cnt} 个 tensor 键"
        ));
    }

    let mut unreferenced_shards = Vec::new();
    for f in all_files {
        if is_safetensors_file(f)
            && parent_posix_dir(f) == base_dir
            && !referenced_shards_set.contains(f)
        {
            unreferenced_shards.push(f.clone());
        }
    }
    if !unreferenced_shards.is_empty() {
        warnings.push(format!(
            "同目录下存在 {} 个未被该索引引用的 .safetensors 分片",
            unreferenced_shards.len()
        ));
    }

    if let Some(meta_total) = parsed
        .get("metadata")
        .and_then(|m| m.get("total_size"))
        .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
    {
        let mut actual_data_sum: u64 = 0;
        let mut all_inspected = true;
        for s in &referenced_shards_set {
            if let Some(insp) = shard_inspections.get(s) {
                actual_data_sum = actual_data_sum.saturating_add(insp.info.data_bytes);
            } else {
                all_inspected = false;
            }
        }
        if all_inspected && actual_data_sum != meta_total {
            warnings.push(format!(
                "metadata.total_size ({meta_total}) 与引用分片数据区字节总和 ({actual_data_sum}) 不一致"
            ));
        }
    }

    IndexCheckSummary {
        path: index_rel.to_string(),
        referenced_shards: referenced_shards_set.len(),
        referenced_tensors: weight_map.len(),
        valid: errors.is_empty(),
        errors,
        index_errors,
        missing_tensor_shards: missing_tensor_shards_set.into_iter().collect(),
        warnings,
        bad_shards: bad_shards_set.into_iter().collect(),
        unreferenced_shards,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::{tempdir, NamedTempFile};

    fn write_temp_bytes(bytes: &[u8]) -> NamedTempFile {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(bytes).unwrap();
        f.flush().unwrap();
        f
    }

    fn build_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let hb = header_json.as_bytes();
        let mut buf = Vec::with_capacity(8 + hb.len() + payload.len());
        buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        buf.extend_from_slice(hb);
        buf.extend_from_slice(payload);
        buf
    }

    #[test]
    fn valid_safetensors_and_empty_header() {
        let header = r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let bytes = build_safetensors(header, &[0u8; 8]);
        let f = write_temp_bytes(&bytes);
        let insp = inspect_safetensors_file(
            f.path(),
            bytes.len() as u64,
            DEFAULT_MAX_HEADER_SIZE,
            false,
        );
        assert!(insp.info.valid, "errors: {:?}", insp.info.errors);
        assert_eq!(insp.info.tensor_count, 1);
        assert_eq!(insp.info.data_bytes, 8);
        assert!(insp.tensor_names.contains("w"));

        let empty = build_safetensors("{}", &[]);
        let f2 = write_temp_bytes(&empty);
        let insp2 = inspect_safetensors_file(
            f2.path(),
            empty.len() as u64,
            DEFAULT_MAX_HEADER_SIZE,
            false,
        );
        assert!(insp2.info.valid);
        assert_eq!(insp2.info.tensor_count, 0);
    }

    #[test]
    fn detects_truncation_overlap_overflow_and_unknown_dtype() {
        let header = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let bytes = build_safetensors(header, &[0u8; 10]);
        let f = write_temp_bytes(&bytes);
        let insp = inspect_safetensors_file(
            f.path(),
            bytes.len() as u64,
            DEFAULT_MAX_HEADER_SIZE,
            false,
        );
        assert!(!insp.info.valid);

        let overlap = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#;
        let bytes2 = build_safetensors(overlap, &[0u8; 6]);
        let f2 = write_temp_bytes(&bytes2);
        let insp2 = inspect_safetensors_file(
            f2.path(),
            bytes2.len() as u64,
            DEFAULT_MAX_HEADER_SIZE,
            false,
        );
        assert!(!insp2.info.valid);

        let overflow = r#"{"a":{"dtype":"F32","shape":[9223372036854775807,4],"data_offsets":[0,0]}}"#;
        let bytes3 = build_safetensors(overflow, &[]);
        let f3 = write_temp_bytes(&bytes3);
        let insp3 = inspect_safetensors_file(
            f3.path(),
            bytes3.len() as u64,
            DEFAULT_MAX_HEADER_SIZE,
            false,
        );
        assert!(!insp3.info.valid);

        let exotic = r#"{"q":{"dtype":"F4_E2M1","shape":[4],"data_offsets":[0,2]}}"#;
        let bytes4 = build_safetensors(exotic, &[0u8; 2]);
        let f4 = write_temp_bytes(&bytes4);
        let insp_warn = inspect_safetensors_file(
            f4.path(),
            bytes4.len() as u64,
            DEFAULT_MAX_HEADER_SIZE,
            false,
        );
        assert!(insp_warn.info.valid);
        assert!(!insp_warn.info.warnings.is_empty());

        let insp_strict = inspect_safetensors_file(
            f4.path(),
            bytes4.len() as u64,
            DEFAULT_MAX_HEADER_SIZE,
            true,
        );
        assert!(!insp_strict.info.valid);
    }

    #[test]
    fn corrupt_header_length_rejected() {
        let mut bad = Vec::new();
        bad.extend_from_slice(&u64::MAX.to_le_bytes());
        bad.extend_from_slice(b"{}");
        let f = write_temp_bytes(&bad);
        let insp = inspect_safetensors_file(
            f.path(),
            bad.len() as u64,
            DEFAULT_MAX_HEADER_SIZE,
            false,
        );
        assert!(!insp.info.valid);
    }

    #[test]
    fn index_uninspected_shard_warning_is_deduplicated() {
        let dir = tempdir().unwrap();
        let idx = serde_json::json!({
            "weight_map": {
                "t1": "model-00001.safetensors",
                "t2": "model-00001.safetensors",
                "t3": "model-00001.safetensors",
                "t4": "model-00001.safetensors"
            }
        });
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .unwrap();
        let mut files = BTreeSet::new();
        files.insert("model-00001.safetensors".to_string());
        files.insert("model.safetensors.index.json".to_string());
        let summary = validate_index_file(
            dir.path(),
            "model.safetensors.index.json",
            &HashMap::new(),
            &files,
        );
        assert!(summary.valid);
        assert_eq!(summary.warnings.len(), 1);
    }
}
