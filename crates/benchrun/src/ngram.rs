//! Endpoint runs can use a different physical table than the second base file.
use serde_json::{Value, json};
use std::path::Path;

pub(super) fn manifest(
    path: &Path,
    replacement: Option<&Path>,
    server: &Value,
) -> Result<Value, String> {
    // Keep older endpoints and llama-server usable without claiming they verified a replacement.
    if server.is_null() && replacement.is_none() {
        return Ok(super::model(path, None));
    }
    let hashes = check_server(server)?;
    if !path.try_exists().map_err(|e| e.to_string())? && replacement.is_none() {
        // A remote-only client has no local files to compare. Attribute only server-provided hashes.
        let mut info = json!({"path": null, "shards": [], "chat_template_sha256": null});
        if hashes {
            info["shards"] = json!([
                {"sha256": server["primary_sha256"]},
                {"sha256": server["file_sha256"], "size": server["mapped_bytes"]},
            ]);
        }
        info["ngram"] = server.clone();
        return Ok(info);
    }
    let w = model::Weights::open_with_ngram(path, replacement, false).map_err(|e| e.to_string())?;
    let t = w.ngram;
    if server["source"] != t.source()
        || server["format"] != t.format.name()
        || server["bytes"] != t.bytes
        || server["row_bytes"] != t.row_bytes
        || server["offset"] != t.offset
        || server["mapped_bytes"] != t.mapped_bytes
    {
        return Err(
            "server and client n-gram selections differ. Check --ngram and AMD_ENGINE_NGRAM".into(),
        );
    }
    let mut info = super::model(path, Some(&w.model));
    if hashes {
        check_hashes(&info["shards"], server)?;
    }
    info["ngram"] = server.clone();
    Ok(info)
}

fn check_server(server: &Value) -> Result<bool, String> {
    if !matches!(server["source"].as_str(), Some("bundled" | "replacement"))
        || !matches!(server["format"].as_str(), Some("IQ4_NL" | "BF16"))
    {
        return Err("server did not report a supported n-gram selection".into());
    }
    let stride: u64 = if server["format"] == "BF16" { 256 } else { 72 };
    let bytes = model::ngram::ROWS * stride;
    if server["row_bytes"] != stride
        || server["bytes"] != bytes
        || !server["offset"]
            .as_u64()
            .and_then(|off| off.checked_add(bytes))
            .zip(server["mapped_bytes"].as_u64())
            .is_some_and(|(end, length)| end <= length)
    {
        return Err("server reported inconsistent n-gram file bounds".into());
    }
    let stock = server["source"] == "bundled" && server["format"] == "IQ4_NL";
    let names = ["primary_sha256", "file_sha256", "payload_sha256"];
    if stock && names.iter().all(|&k| server[k].is_null()) {
        return Ok(false);
    }
    if !names.iter().all(|&k| {
        server[k]
            .as_str()
            .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
    }) {
        return Err("need server n-gram metadata and SHA-256 for alternate weights. Start amd-engine-server with --hash-weights".into());
    }
    Ok(true)
}

fn check_hashes(shards: &Value, server: &Value) -> Result<(), String> {
    if shards[0]["sha256"] != server["primary_sha256"]
        || shards[1]["sha256"] != server["file_sha256"]
    {
        return Err(
            "server and client SHA-256 differ for the primary weights or selected n-gram file"
                .into(),
        );
    }
    Ok(())
}

#[test]
fn endpoint_checks_alternate_tables_and_preserves_legacy_stock() {
    let mut server = json!({"source":"bundled","format":"IQ4_NL", "offset":192,
        "row_bytes":72,"bytes":model::ngram::ROWS*72,"mapped_bytes":model::ngram::ROWS*72+192});
    assert!(!check_server(&server).unwrap());
    server["source"] = json!("replacement");
    assert!(check_server(&server).is_err());
    server["source"] = json!("bundled");
    server["format"] = json!("BF16");
    server["row_bytes"] = json!(256);
    server["bytes"] = json!(model::ngram::ROWS * 256);
    server["mapped_bytes"] = json!(model::ngram::ROWS * 256 + 192);
    assert!(check_server(&server).is_err());
    server["primary_sha256"] = json!("a".repeat(64));
    server["file_sha256"] = json!("b".repeat(64));
    assert!(check_server(&server).is_err());
    server["payload_sha256"] = json!("c".repeat(64));
    assert!(check_server(&server).unwrap());
    let mut shards = json!([{"sha256":"a".repeat(64)},{"sha256":"b".repeat(64)}]);
    assert!(check_hashes(&shards, &server).is_ok());
    shards[1]["sha256"] = json!("d".repeat(64));
    assert!(check_hashes(&shards, &server).is_err());
    assert!(check_server(&Value::Null).is_err());
    let missing = Path::new(env!("CARGO_MANIFEST_DIR")).join("absent-remote-test.gguf");
    let remote = manifest(&missing, None, &server).unwrap();
    assert_eq!(remote["shards"][1]["sha256"], server["file_sha256"]);
    assert!(remote["path"].is_null());
    server["offset"] = json!(u64::MAX);
    assert!(manifest(&missing, None, &server).is_err());
}
