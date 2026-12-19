use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;
use tempfile::tempdir;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_stsign"))
}

fn run_stsign(args: &[&str]) -> Output {
    bin().args(args).output().expect("failed to execute stsign")
}

fn assert_ok(out: &Output, ctx: &str) {
    assert!(
        out.status.success(),
        "{ctx} failed (code {:?})\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn build_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
    let hb = header_json.as_bytes();
    let mut buf = Vec::with_capacity(8 + hb.len() + payload.len());
    buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    buf.extend_from_slice(hb);
    buf.extend_from_slice(payload);
    buf
}

fn copy_dir_all(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let ty = entry.file_type().unwrap();
        let dest_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &dest_path);
        } else {
            fs::copy(entry.path(), dest_path).unwrap();
        }
    }
}

fn create_synthetic_model(root: &Path, tag: u8) {
    fs::create_dir_all(root.join("tokenizer")).unwrap();
    fs::create_dir_all(root.join(".cache")).unwrap();
    fs::write(root.join(".cache").join("junk.tmp"), b"ignored-cache-file").unwrap();

    let mut total_size = 0usize;
    let mut weight_map = serde_json::Map::new();

    for i in 1..=4usize {
        let name = format!("model-0000{i}-of-00004.safetensors");
        let tensor_key = format!("model.layers.{i}.weight");
        let payload_len = 64usize;
        let payload: Vec<u8> = (0..payload_len)
            .map(|b| (b as u8).wrapping_add(i as u8).wrapping_add(tag))
            .collect();
        let header = format!(
            r#"{{"__metadata__":{{"format":"pt"}},"{tensor_key}":{{"dtype":"BF16","shape":[2,16],"data_offsets":[0,{payload_len}]}}}}"#
        );
        let bytes = build_safetensors(&header, &payload);
        fs::write(root.join(&name), bytes).unwrap();
        weight_map.insert(tensor_key, Value::String(name));
        total_size += payload_len;
    }

    let index = serde_json::json!({
        "metadata": { "total_size": total_size },
        "weight_map": weight_map
    });
    fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("config.json"),
        format!(r#"{{"model_type":"deepseek_test","tag":{tag}}}"#),
    )
    .unwrap();
    fs::write(
        root.join("tokenizer").join("tokenizer.json"),
        format!(r#"{{"vocab_size":1024,"tag":{tag}}}"#),
    )
    .unwrap();
}

fn s(p: &Path) -> String {
    p.to_string_lossy().to_string()
}

fn read_json(p: &Path) -> Value {
    let bytes = fs::read(p).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[test]
fn full_airgapped_sha256_workflow_and_security_guards() {
    let tmp = tempdir().unwrap();
    let src = tmp.path().join("source_model");
    let dst = tmp.path().join("offline_target");
    let meta = tmp.path().join("transfer_meta");
    let patch = tmp.path().join("patch_bundle");
    let backup = tmp.path().join("backup");
    fs::create_dir_all(&meta).unwrap();

    create_synthetic_model(&src, 1);

    let priv_key = meta.join("stsign_ed25519.key");
    let pub_key = meta.join("stsign_ed25519.pub");
    let manifest = meta.join("stsign-manifest.json");
    let sums = meta.join("SHA256SUMS");

    // 1. keygen
    let out = run_stsign(&["keygen", "--out-dir", &s(&meta)]);
    assert_ok(&out, "keygen");
    assert!(priv_key.exists() && pub_key.exists());

    // 2. check healthy source
    let out = run_stsign(&["check", "--dir", &s(&src)]);
    assert_ok(&out, "check source");

    // 3. sign source with Ed25519 + SHA256SUMS
    let out = run_stsign(&[
        "sign",
        "--dir",
        &s(&src),
        "--out",
        &s(&manifest),
        "--algo",
        "sha256",
        "--sign-key",
        &s(&priv_key),
        "--sha256sums",
        &s(&sums),
    ]);
    assert_ok(&out, "sign");
    assert!(manifest.exists());
    assert!(PathBuf::from(format!("{}.sha256", s(&manifest))).exists());
    assert!(PathBuf::from(format!("{}.sig", s(&manifest))).exists());
    assert!(sums.exists());

    let sums_text = fs::read_to_string(&sums).unwrap();
    assert!(!sums_text.contains('\r'), "SHA256SUMS must use LF endings");
    assert!(!sums_text.contains(".cache/junk.tmp"));
    assert_eq!(sums_text.lines().count(), 7); // 4 shards + index + config + tokenizer/tokenizer.json

    let m_json = read_json(&manifest);
    let m_id = m_json["manifest_id"].as_str().unwrap().to_string();

    // 3b. reuse-unchanged produces identical manifest_id
    let manifest2 = meta.join("stsign-manifest-2.json");
    let out = run_stsign(&[
        "sign",
        "--dir",
        &s(&src),
        "--out",
        &s(&manifest2),
        "--reuse-unchanged",
        &s(&manifest),
    ]);
    assert_ok(&out, "sign reuse-unchanged");
    assert_eq!(read_json(&manifest2)["manifest_id"].as_str().unwrap(), m_id);

    // 4. Copy to offline target and verify clean pass (both full and quick)
    copy_dir_all(&src, &dst);
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--verify-key",
        &s(&pub_key),
        "--require-self-checksum",
        "--require-sig",
    ]);
    assert_ok(&out, "verify healthy full");

    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--quick",
        "--verify-key",
        &s(&pub_key),
    ]);
    assert_ok(&out, "verify healthy quick");

    // 5. Inject realistic transfer corruptions on offline target
    // - missing
    fs::remove_file(dst.join("model-00001-of-00004.safetensors")).unwrap();
    // - size_mismatch (truncated)
    let f2 = dst.join("model-00002-of-00004.safetensors");
    let mut b2 = fs::read(&f2).unwrap();
    b2.truncate(b2.len() - 12);
    fs::write(&f2, b2).unwrap();
    // - hash_mismatch (silent payload bit-flip, header remains valid, exact same size)
    let f3 = dst.join("model-00003-of-00004.safetensors");
    let mut b3 = fs::read(&f3).unwrap();
    let last = b3.len() - 1;
    b3[last] ^= 0x01;
    fs::write(&f3, b3).unwrap();
    // - header_invalid (corrupt byte inside header JSON, exact same size)
    let f4 = dst.join("model-00004-of-00004.safetensors");
    let mut b4 = fs::read(&f4).unwrap();
    b4[12] = b'!';
    fs::write(&f4, b4).unwrap();
    // - hash_mismatch on nested non-safetensors file
    let tok = dst.join("tokenizer").join("tokenizer.json");
    let mut bt = fs::read(&tok).unwrap();
    bt[2] = b'X';
    fs::write(&tok, bt).unwrap();
    // - extra file
    fs::write(dst.join("stale-extra.safetensors"), b"stale").unwrap();

    // 6. Quick verify detects missing/size/header immediately (exit code 2)
    let quick_report = meta.join("quick-report.json");
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--quick",
        "--report",
        &s(&quick_report),
    ]);
    assert_eq!(out.status.code(), Some(2), "quick verify should report mismatches");
    let qr = read_json(&quick_report);
    assert_eq!(qr["verify_mode"], "quick");
    assert_eq!(qr["summary"]["missing"], 1);
    assert_eq!(qr["summary"]["size_mismatch"], 1);
    assert_eq!(qr["summary"]["header_invalid"], 1);
    assert_eq!(qr["summary"]["quick_ok"], 4);

    // 7. Full verify finds ALL 5 bad files + 1 extra (exit code 2)
    let full_report = meta.join("verify-report.json");
    let bad_list = meta.join("bad-files.txt");
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--verify-key",
        &s(&pub_key),
        "--report",
        &s(&full_report),
        "--bad-list",
        &s(&bad_list),
    ]);
    assert_eq!(out.status.code(), Some(2), "full verify should exit 2");
    let fr = read_json(&full_report);
    assert_eq!(fr["summary"]["missing"], 1);
    assert_eq!(fr["summary"]["size_mismatch"], 1);
    assert_eq!(fr["summary"]["header_invalid"], 1);
    assert_eq!(fr["summary"]["hash_mismatch"], 2);
    assert_eq!(fr["summary"]["extra"], 1);
    assert_eq!(fr["summary"]["files_to_transfer"], 5);

    let bad_lines: Vec<String> = fs::read_to_string(&bad_list)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        bad_lines,
        vec![
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
            "tokenizer/tokenizer.json",
        ]
    );

    // 8. extract --dry-run must NOT create patch dir
    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src),
        "--report",
        &s(&full_report),
        "--manifest",
        &s(&manifest),
        "--verify-key",
        &s(&pub_key),
        "--out",
        &s(&patch),
        "--dry-run",
    ]);
    assert_ok(&out, "extract dry-run");
    assert!(!patch.exists());

    // 9. extract real patch bundle with signature
    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src),
        "--report",
        &s(&full_report),
        "--manifest",
        &s(&manifest),
        "--verify-key",
        &s(&pub_key),
        "--sign-key",
        &s(&priv_key),
        "--out",
        &s(&patch),
    ]);
    assert_ok(&out, "extract patch");
    assert!(patch.join("patch-manifest.json").exists());
    assert!(patch.join("patch-manifest.json.sha256").exists());
    assert!(patch.join("patch-manifest.json.sig").exists());
    assert!(patch.join("tokenizer").join("tokenizer.json").exists());
    assert!(!patch.join("config.json").exists());
    assert!(!patch.join("model.safetensors.index.json").exists());

    // 9b. Idempotent re-extract skips existing valid files
    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src),
        "--report",
        &s(&full_report),
        "--manifest",
        &s(&manifest),
        "--out",
        &s(&patch),
        "--dry-run",
    ]);
    assert_ok(&out, "extract resume dry-run");
    assert!(String::from_utf8_lossy(&out.stdout).contains("已有效跳过: 5 个文件"));

    // 10. import --dry-run leaves target broken
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--verify-key",
        &s(&pub_key),
        "--dry-run",
    ]);
    assert_ok(&out, "import dry-run");
    assert!(!dst.join("model-00001-of-00004.safetensors").exists());

    // 11. real incremental import with backup + verify-after
    let final_report = meta.join("final-report.json");
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--verify-key",
        &s(&pub_key),
        "--require-self-checksum",
        "--require-sig",
        "--backup-dir",
        &s(&backup),
        "--verify-after",
        "--report",
        &s(&final_report),
    ]);
    assert_ok(&out, "import with backup and verify-after");
    assert!(backup.join("model-00002-of-00004.safetensors").exists());
    assert!(backup.join("tokenizer").join("tokenizer.json").exists());
    assert!(!backup.join("model-00001-of-00004.safetensors").exists()); // was missing, not replaced

    let fin = read_json(&final_report);
    assert_eq!(fin["summary"]["ok"], 7);
    assert_eq!(fin["summary"]["files_to_transfer"], 0);
    assert_eq!(fin["summary"]["extra"], 1);

    // 11b. Re-running import is fully idempotent (skips all 5)
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--dry-run",
    ]);
    assert_ok(&out, "import idempotent dry-run");
    assert!(String::from_utf8_lossy(&out.stdout).contains("跳过(已健康) 5"));

    // 11c. --strict-extra flags the stale extra file
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--strict-extra",
    ]);
    assert_eq!(out.status.code(), Some(2));

    // 12. Security boundary: tampered manifest fails with EXIT_TRUST (3)
    let bad_manifest = meta.join("tampered-manifest.json");
    let mut m_bytes = fs::read(&manifest).unwrap();
    m_bytes.push(b' ');
    fs::write(&bad_manifest, &m_bytes).unwrap();
    fs::copy(
        format!("{}.sig", s(&manifest)),
        format!("{}.sig", s(&bad_manifest)),
    )
    .unwrap();
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&bad_manifest),
        "--verify-key",
        &s(&pub_key),
    ]);
    assert_eq!(out.status.code(), Some(3));

    // 13. Security boundary: mismatched model manifest_id rejected (EXIT_TRUST 3)
    let src_b = tmp.path().join("other_model");
    create_synthetic_model(&src_b, 99);
    let manifest_b = meta.join("manifest-b.json");
    let out = run_stsign(&["sign", "--dir", &s(&src_b), "--out", &s(&manifest_b)]);
    assert_ok(&out, "sign model b");

    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src_b),
        "--report",
        &s(&full_report),
        "--manifest",
        &s(&manifest_b),
        "--out",
        &s(&tmp.path().join("bad_patch")),
    ]);
    assert_eq!(out.status.code(), Some(3));

    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&dst),
        "--manifest",
        &s(&manifest_b),
    ]);
    assert_eq!(out.status.code(), Some(3));

    // 14. Security boundary: corrupted patch file fails import and preserves intact target
    let p_file = patch.join("model-00003-of-00004.safetensors");
    let orig_target_bytes = fs::read(dst.join("model-00003-of-00004.safetensors")).unwrap();
    let mut corrupt_patch_bytes = fs::read(&p_file).unwrap();
    let patch_last = corrupt_patch_bytes.len() - 1;
    corrupt_patch_bytes[patch_last] ^= 0xFF;
    fs::write(&p_file, corrupt_patch_bytes).unwrap();
    // Temporarily flip target file so import attempts to replace it instead of skipping
    let mut diff_target = orig_target_bytes.clone();
    let target_last = diff_target.len() - 1;
    diff_target[target_last] ^= 0x0F;
    fs::write(dst.join("model-00003-of-00004.safetensors"), &diff_target).unwrap();

    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&dst),
        "--manifest",
        &s(&manifest),
    ]);
    assert_eq!(out.status.code(), Some(2));
    // Original target bytes untouched and no temp file left behind
    assert_eq!(
        fs::read(dst.join("model-00003-of-00004.safetensors")).unwrap(),
        diff_target
    );
    let leftover_tmps: Vec<_> = fs::read_dir(&dst)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".stsign.tmp"))
        .collect();
    assert!(leftover_tmps.is_empty(), "leftover temp files: {leftover_tmps:?}");
}

#[test]
fn blake3_list_glob_and_corrupt_source_guard() {
    let tmp = tempdir().unwrap();
    let src = tmp.path().join("src");
    let dst = tmp.path().join("dst");
    let patch_list = tmp.path().join("patch_list");
    let patch_glob = tmp.path().join("patch_glob");
    let manifest = tmp.path().join("b3-manifest.json");

    create_synthetic_model(&src, 7);

    // Sign with blake3
    let out = run_stsign(&[
        "sign",
        "--dir",
        &s(&src),
        "--out",
        &s(&manifest),
        "--algo",
        "blake3",
    ]);
    assert_ok(&out, "sign blake3");

    // Extract via --list with comment + CRLF + backslash
    let list_file = tmp.path().join("files.txt");
    fs::write(
        &list_file,
        "# manual selection\r\nmodel-00002-of-00004.safetensors\r\ntokenizer\\tokenizer.json\r\n",
    )
    .unwrap();
    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src),
        "--list",
        &s(&list_file),
        "--manifest",
        &s(&manifest),
        "--out",
        &s(&patch_list),
    ]);
    assert_ok(&out, "extract via list");
    assert!(patch_list.join("model-00002-of-00004.safetensors").exists());
    assert!(patch_list.join("tokenizer").join("tokenizer.json").exists());
    assert!(!patch_list.join("model-00001-of-00004.safetensors").exists());

    // Extract via standalone --include / --exclude (no manifest)
    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src),
        "--include",
        "*.safetensors",
        "--exclude",
        "*00001*",
        "--out",
        &s(&patch_glob),
    ]);
    assert_ok(&out, "extract via glob");
    assert!(!patch_glob.join("model-00001-of-00004.safetensors").exists());
    assert!(patch_glob.join("model-00003-of-00004.safetensors").exists());
    assert!(!patch_glob.join("config.json").exists());

    // Import patch_list into empty target dir (adding missing files)
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch_list),
        "--target",
        &s(&dst),
        "--manifest",
        &s(&manifest),
    ]);
    assert_ok(&out, "import blake3 partial patch");
    assert!(dst.join("model-00002-of-00004.safetensors").exists());
    assert!(dst.join("tokenizer").join("tokenizer.json").exists());

    // Corrupt source file -> sign must refuse (exit 2) unless --allow-invalid
    let bad_src = tmp.path().join("bad_src");
    create_synthetic_model(&bad_src, 3);
    let mut bytes = fs::read(bad_src.join("model-00001-of-00004.safetensors")).unwrap();
    bytes.truncate(bytes.len() - 4);
    fs::write(bad_src.join("model-00001-of-00004.safetensors"), bytes).unwrap();

    let out = run_stsign(&[
        "sign",
        "--dir",
        &s(&bad_src),
        "--out",
        &s(&tmp.path().join("should-fail.json")),
    ]);
    assert_eq!(out.status.code(), Some(2));

    let out = run_stsign(&[
        "sign",
        "--dir",
        &s(&bad_src),
        "--out",
        &s(&tmp.path().join("allowed.json")),
        "--allow-invalid",
    ]);
    assert_ok(&out, "sign with --allow-invalid");
}

#[test]
fn verify_quick_catches_index_json_corruptions() {
    let tmp = tempdir().unwrap();
    let src = tmp.path().join("src");
    let dst = tmp.path().join("dst");
    let manifest = tmp.path().join("manifest.json");
    create_synthetic_model(&src, 5);
    assert_ok(
        &run_stsign(&["sign", "--dir", &s(&src), "--out", &s(&manifest)]),
        "sign",
    );

    // Case A: renamed tensor key in weight_map (shard remains QuickOk!)
    copy_dir_all(&src, &dst);
    let idx_path = dst.join("model.safetensors.index.json");
    let orig_idx = fs::read_to_string(&idx_path).unwrap();
    fs::write(
        &idx_path,
        orig_idx.replace("model.layers.1.weight", "model.layers.1.weighX"),
    )
    .unwrap();
    let report_a = tmp.path().join("report_a.json");
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--quick",
        "--report",
        &s(&report_a),
    ]);
    assert_eq!(out.status.code(), Some(2), "renamed tensor key must fail quick verify");
    assert_eq!(read_json(&report_a)["summary"]["index_mismatch"], 1);

    // Case B: equal-size illegal traversal path mixed with valid entries
    let old_shard_1 = "model-00001-of-00004.safetensors";
    let evil_shard_1 = "../x01-of-00004.safetensors.xxxx";
    assert_eq!(old_shard_1.len(), evil_shard_1.len());
    let idx_b = orig_idx.replace(old_shard_1, evil_shard_1);
    assert_eq!(idx_b.len(), orig_idx.len());
    fs::write(&idx_path, idx_b).unwrap();
    let report_b = tmp.path().join("report_b.json");
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--quick",
        "--report",
        &s(&report_b),
    ]);
    assert_eq!(out.status.code(), Some(2), "illegal shard path in index must fail quick verify");
    assert_eq!(read_json(&report_b)["summary"]["index_mismatch"], 1);

    // Case C: equal-size non-string shard value mixed with valid entries
    let old_quoted_2 = "\"model-00002-of-00004.safetensors\"";
    let null_value_2 = "null                              ";
    assert_eq!(old_quoted_2.len(), null_value_2.len());
    let idx_c = orig_idx.replace(old_quoted_2, null_value_2);
    assert_eq!(idx_c.len(), orig_idx.len());
    fs::write(&idx_path, idx_c).unwrap();
    let report_c = tmp.path().join("report_c.json");
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--quick",
        "--report",
        &s(&report_c),
    ]);
    assert_eq!(out.status.code(), Some(2), "non-string shard entry in index must fail quick verify");
    assert_eq!(read_json(&report_c)["summary"]["index_mismatch"], 1);
}

#[test]
fn import_rejects_forged_patch_manifest_even_with_matching_base_id() {
    let tmp = tempdir().unwrap();
    let src = tmp.path().join("src");
    let dst = tmp.path().join("dst");
    let patch = tmp.path().join("forged_patch");
    let manifest = tmp.path().join("manifest.json");
    fs::create_dir_all(&patch).unwrap();
    create_synthetic_model(&src, 11);
    copy_dir_all(&src, &dst);

    assert_ok(
        &run_stsign(&["sign", "--dir", &s(&src), "--out", &s(&manifest)]),
        "sign",
    );
    let m = read_json(&manifest);
    let m_id = m["manifest_id"].as_str().unwrap();

    // First extract a real patch via --include to reuse a valid patch structure/patch_id helper
    let evil_dir = tmp.path().join("evil_src");
    fs::create_dir_all(&evil_dir).unwrap();
    fs::write(evil_dir.join("evil.bin"), b"unauthorized-payload").unwrap();
    assert_ok(
        &run_stsign(&[
            "extract",
            "--source",
            &s(&evil_dir),
            "--include",
            "*.bin",
            "--out",
            &s(&patch),
        ]),
        "extract evil",
    );

    // Forge base_manifest_id to match master manifest (and leave patch_id stale or recompute via sha256)
    let pm_path = patch.join("patch-manifest.json");
    let mut pm = read_json(&pm_path);
    pm["base_manifest_id"] = Value::String(m_id.to_string());
    // Compute exact matching patch_id using extract? Better: write an in-test length-prefixed SHA-256!
    // We can compute it using the same canonical layout via a tiny local helper.
    let evil_hash = pm["files"][0]["hash"].as_str().unwrap().to_string();
    let evil_size = pm["files"][0]["size"].as_u64().unwrap();
    let forged_patch_id = {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        let upd = |hasher: &mut Sha256, b: &[u8]| {
            hasher.update((b.len() as u64).to_le_bytes());
            hasher.update(b);
        };
        upd(&mut h, b"stsign-patch-id-v1");
        upd(&mut h, m_id.as_bytes());
        upd(&mut h, b"sha256");
        h.update(1u64.to_le_bytes());
        upd(&mut h, b"evil.bin");
        h.update(evil_size.to_le_bytes());
        upd(&mut h, evil_hash.as_bytes());
        hex::encode(h.finalize())
    };
    pm["patch_id"] = Value::String(forged_patch_id);
    let raw = serde_json::to_vec_pretty(&pm).unwrap();
    fs::write(&pm_path, &raw).unwrap();
    let pm_sha = {
        use sha2::{Digest, Sha256};
        hex::encode(Sha256::digest(&raw))
    };
    fs::write(
        patch.join("patch-manifest.json.sha256"),
        format!("{pm_sha}  patch-manifest.json\n"),
    )
    .unwrap();

    // Must be rejected with EXIT_TRUST (3) and evil.bin must NOT be written
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&dst),
        "--manifest",
        &s(&manifest),
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(!dst.join("evil.bin").exists());
}

#[test]
fn cli_exit_codes_dry_run_overlaps_and_trust_guards() {
    let tmp = tempdir().unwrap();
    let src = tmp.path().join("src");
    let manifest = tmp.path().join("manifest.json");
    create_synthetic_model(&src, 2);
    assert_ok(
        &run_stsign(&["sign", "--dir", &s(&src), "--out", &s(&manifest)]),
        "sign",
    );

    // 1. Invalid CLI flag exits 1 (not 2)
    let out = run_stsign(&["--not-a-real-flag"]);
    assert_eq!(out.status.code(), Some(1));
    let out = run_stsign(&["verify", "--not-a-real-flag"]);
    assert_eq!(out.status.code(), Some(1));

    // 2. keygen identical private/public paths rejected (exit 1)
    let same_key = tmp.path().join("same.key");
    let out = run_stsign(&["keygen", "--private", &s(&same_key), "--public", &s(&same_key)]);
    assert_eq!(out.status.code(), Some(1));

    // 3. extract overlapping --source and --out rejected (exit 1)
    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src),
        "--include",
        "*.json",
        "--out",
        &s(&src.join("nested_patch")),
    ]);
    assert_eq!(out.status.code(), Some(1));

    // 4. extract --manifest rejects --list containing file not in manifest (exit 3)
    let bad_list = tmp.path().join("bad_list.txt");
    fs::write(&bad_list, "not-in-manifest.bin\n").unwrap();
    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src),
        "--manifest",
        &s(&manifest),
        "--list",
        &s(&bad_list),
        "--out",
        &s(&tmp.path().join("p_out")),
    ]);
    assert_eq!(out.status.code(), Some(3));

    // 5. import --dry-run must NOT create non-existent --target
    let patch = tmp.path().join("patch");
    assert_ok(
        &run_stsign(&[
            "extract",
            "--source",
            &s(&src),
            "--manifest",
            &s(&manifest),
            "--include",
            "config.json",
            "--out",
            &s(&patch),
        ]),
        "extract config",
    );
    let non_existent_target = tmp.path().join("should_not_exist");
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&non_existent_target),
        "--manifest",
        &s(&manifest),
        "--dry-run",
    ]);
    assert_ok(&out, "import dry-run");
    assert!(!non_existent_target.exists());

    // 6. import explicit missing --patch-manifest must fail (exit 1)
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--patch-manifest",
        &s(&tmp.path().join("does-not-exist.json")),
        "--target",
        &s(&non_existent_target),
        "--manifest",
        &s(&manifest),
    ]);
    assert_eq!(out.status.code(), Some(1));

    // 7. import --allow-unverified combined with --require-sig must fail (exit 3)
    let bare_patch = tmp.path().join("bare_patch");
    fs::create_dir_all(&bare_patch).unwrap();
    fs::write(bare_patch.join("config.json"), b"{}").unwrap();
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&bare_patch),
        "--target",
        &s(&non_existent_target),
        "--allow-unverified",
        "--require-sig",
    ]);
    assert_eq!(out.status.code(), Some(3));

    // 8. Tampered verify-report.json rejected via report_id check (exit 3)
    let report = tmp.path().join("verify-report.json");
    assert_ok(
        &run_stsign(&[
            "verify",
            "--dir",
            &s(&src),
            "--manifest",
            &s(&manifest),
            "--report",
            &s(&report),
        ]),
        "verify report",
    );
    let mut r = read_json(&report);
    r["files"][0]["status"] = Value::String("missing".into());
    fs::write(&report, serde_json::to_vec_pretty(&r).unwrap()).unwrap();
    let out = run_stsign(&[
        "extract",
        "--source",
        &s(&src),
        "--report",
        &s(&report),
        "--out",
        &s(&tmp.path().join("p_tampered")),
    ]);
    assert_eq!(out.status.code(), Some(3));

    // 9. verify --skip-header deduplicates warnings per shard
    let skip_report = tmp.path().join("skip-header-report.json");
    let out = run_stsign(&[
        "verify",
        "--dir",
        &s(&src),
        "--manifest",
        &s(&manifest),
        "--skip-header",
        "--report",
        &s(&skip_report),
    ]);
    assert_ok(&out, "verify skip-header");
    let sr = read_json(&skip_report);
    let warnings = sr["index_summaries"][0]["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 4); // exactly 1 warning per shard (4 shards)

    // 10. import --patch D --target D rejected (exit 1)
    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&patch),
        "--manifest",
        &s(&manifest),
    ]);
    assert_eq!(out.status.code(), Some(1));
}

#[cfg(unix)]
#[test]
fn import_replaces_unreadable_target_file() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempdir().unwrap();
    let src = tmp.path().join("src");
    let dst = tmp.path().join("dst");
    let patch = tmp.path().join("patch");
    let manifest = tmp.path().join("manifest.json");
    create_synthetic_model(&src, 13);
    copy_dir_all(&src, &dst);

    assert_ok(
        &run_stsign(&["sign", "--dir", &s(&src), "--out", &s(&manifest)]),
        "sign",
    );
    assert_ok(
        &run_stsign(&[
            "extract",
            "--source",
            &s(&src),
            "--manifest",
            &s(&manifest),
            "--include",
            "model-00001-of-00004.safetensors",
            "--out",
            &s(&patch),
        ]),
        "extract shard 1",
    );

    // Make target file unreadable (same size) so pre-flight hash fails with EACCES
    let bad_file = dst.join("model-00001-of-00004.safetensors");
    fs::set_permissions(&bad_file, fs::Permissions::from_mode(0o000)).unwrap();

    let out = run_stsign(&[
        "import",
        "--patch",
        &s(&patch),
        "--target",
        &s(&dst),
        "--manifest",
        &s(&manifest),
        "--verify-after",
    ]);
    assert_ok(&out, "import replacing unreadable target");
}
