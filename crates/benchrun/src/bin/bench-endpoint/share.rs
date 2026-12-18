//! Only carry the configuration needed to match runs. The full model
//! listing can contain a local installation path, aliases and service URLs.
use serde_json::{Value, json};

pub(super) fn name(s: &str) -> &str {
    s.rsplit(['/', '\\']).next().unwrap_or_default()
}

pub(super) fn server(entry: &Value) -> Value {
    let mut meta = entry["meta"].clone();
    if let Some(engine) = meta.get_mut("engine").and_then(Value::as_object_mut) {
        engine.remove("binary");
        engine.remove("binary_mtime");
    }
    json!({"entry":{"meta":{"engine":meta["engine"],"n_ctx":meta["n_ctx"],"n_vocab":meta["n_vocab"]}}})
}

#[test]
fn keep_configuration_without_paths() {
    assert_eq!(name("/private/run/test.json"), "test.json");
    let v = server(
        &json!({"id":"/private/m","path":"/private/file","meta":{"engine":{"binary":"/private/bin","kv":"q8_0"},"n_ctx":131072}}),
    );
    assert!(!v.to_string().contains("/private"));
    assert_eq!(v["entry"]["meta"]["engine"]["kv"], "q8_0");
}
