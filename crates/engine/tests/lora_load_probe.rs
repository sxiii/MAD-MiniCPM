//! Loads the real LoRA adapter GGUF (`AMD_ENGINE_LORA`) into the GPU the way the server does and
//! runs every lookup the weight structs make. `cargo test -p engine --release --test lora_load_probe -- --ignored --nocapture`

#[test]
#[ignore = "needs the GPU and AMD_ENGINE_LORA"]
fn adapter_loads_and_lookups() {
    let Some(path) = std::env::var_os("AMD_ENGINE_LORA") else {
        eprintln!("AMD_ENGINE_LORA not set, skipping");
        return;
    };
    let m = gguf::Model::open(&path).unwrap();
    assert!(
        matches!(m.kv("adapter.type"), Some(gguf::Value::Str(s)) if s == "lora"),
        "not an adapter"
    );
    let g = gpu::Gpu::new().unwrap();
    let dw = engine::weights::load_adapter(&g, &m).unwrap();
    println!("alpha {}", dw.lora_alpha);
    let mut n = 0;
    for t in &dw.tensors {
        let Some(base) = t
            .name
            .strip_suffix(".lora_a")
            .or_else(|| t.name.strip_suffix(".lora_b"))
        else {
            continue;
        };
        let Some((block, _)) = base.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
            continue;
        };
        let _ = block;
        let ok = if base.ends_with(".ffn_down_exps.weight") {
            engine::lora::experts(&dw, base, 512, 2048, 256).is_some()
        } else if base.ends_with(".attn_output.weight")
            || base.ends_with(".ssm_out.weight")
            || base.ends_with(".ffn_down_shexp.weight")
        {
            let (k, rows) = if base.ends_with(".ffn_down_shexp.weight") {
                (512, 2048)
            } else {
                (4096, 2048)
            };
            engine::lora::dense(&dw, base, k, rows).is_some()
        } else {
            false
        };
        assert!(ok, "{base}");
        n += 1;
    }
    println!("{n} adapter matrices resolved");
    assert!(n > 0);
}
