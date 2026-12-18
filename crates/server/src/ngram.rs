//! Select and report the host table before the GPU worker starts.
use model::Weights;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub fn load(
    explicit: Option<String>,
    table: Option<String>,
    mtp_q4k: bool,
) -> Result<(Arc<Weights>, model::verify::MtpRevision), String> {
    let replacement = model::ngram::resolve(table.map(Into::into)).map_err(|e| e.to_string())?;
    let path = explicit.map_or_else(model::gguf::locate::find_model, |p| Ok(p.into()))?;
    let w = Arc::new(
        Weights::open_with_ngram(&path, replacement.as_deref(), mtp_q4k)
            .map_err(|e| e.to_string())?,
    );
    eprintln!("amd-engine-server: n-gram {}", w.ngram);
    let mtp = model::verify::mtp_revision(&w.model, w.cfg.n_layer);
    if mtp != model::verify::MtpRevision::Update20261207 {
        eprintln!(
            "amd-engine-server: the MTP block of {} is the {}; the measured speeds need the update of 2026-12-07 (fewer drafts are accepted otherwise)",
            path.display(),
            mtp.name()
        );
    }
    Ok((w, mtp))
}

/// Path-free metadata for --print-config and /v1/models. Hash only on request,
/// from the actual mappings, outside request processing.
pub fn metadata(w: &Weights, hash: bool) -> Value {
    let t = w.ngram;
    let mut value = json!({
        "source": t.source(), "format": t.format.name(), "row_bytes": t.row_bytes,
        "bytes": t.bytes, "offset": t.offset, "mapped_bytes": t.mapped_bytes,
    });
    if hash {
        eprintln!("amd-engine-server: hashing primary weights and selected host table");
        let table = &w.model.files[w.ple_table.t.shard].mmap;
        value["primary_sha256"] = json!(sha256(&w.model.files[0].mmap));
        let (file, payload) = table_hashes(table, t.offset as usize, t.bytes as usize);
        value["file_sha256"] = json!(file);
        value["payload_sha256"] = json!(payload);
    }
    value
}

fn hex(hash: Sha256) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(&mut out, "{byte:02x}").unwrap();
    }
    out
}

fn sha256(bytes: &[u8]) -> String {
    hex(Sha256::new().chain_update(bytes))
}

// Hash both forms during one pass over the table, which may exceed available RAM.
fn table_hashes(file: &[u8], offset: usize, len: usize) -> (String, String) {
    let (header, data) = file.split_at(offset);
    let (data, trailer) = data.split_at(len);
    let mut whole = Sha256::new().chain_update(header);
    let mut payload = Sha256::new();
    for chunk in data.chunks(256 * 1024) {
        whole.update(chunk);
        payload.update(chunk);
    }
    (hex(whole.chain_update(trailer)), hex(payload))
}

#[test]
fn payload_excludes_header_and_padding() {
    let (file, payload) = table_hashes(b"headerabc\0\0", 6, 3);
    assert_eq!(file, sha256(b"headerabc\0\0"));
    assert_eq!(
        payload,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}
