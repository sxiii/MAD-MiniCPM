# Checking Q8 cache accuracy

Use the same model, tokenizer, corpus and frozen llama.cpp CPU and Vulkan
references for each run. See `make-corpus.py` and `refs.sh` for the
`refs/q91b` layout. Set `Q91B_ROOT` to an absolute path to relocate it.
Use a fresh engine label starting with `e` for each configuration. Unset
`Q91B_SETS` so old dumps cannot stand in for skipped sets.

On a free card with enough memory, check the selected device and VRAM
before each GPU test. Stop after a GPU error or reset.

```sh
cargo test --locked --release -p engine --test kvq8 -- --exact kv_q8_vs_f16 --ignored --nocapture

# F16 prefill with a 2,048-token chunk on an XTX with room for it.
# Match the format and actual chunk reported by the server under test.
unset Q91B_SETS
Q91B_ENGINE_LABEL=ecandidate KV_Q8=1 PF_F16=f16 PF_MAX_TOK=2048 \
  cargo test --locked --release -p engine --test prefill -- --exact vs_llama_dump --ignored --nocapture
```

The first test compares Q8 cache cells and next-token distributions with
F16 cache results. The second writes logits for seven sets and does no
scoring. Run the following CPU comparison on the host with the references.

```sh
cargo run --locked --release -p engine --example q91b -- --gate ecandidate
```

All seven sets must pass. Within each set, mean KL(Vulkan ‖ engine) must
be at most mean KL(CPU ‖ Vulkan), and the engine must match at least as
many Vulkan top choices as CPU does. The pooled difference in negative
log likelihood from Vulkan must be within two paired standard errors of
zero. The check uses unrounded values for 6,971 scored targets. Other
chat turns and the older strict CPU comparison are reported separately.
Retain the per-set results and compare endpoint output hashes before
considering any change to serving defaults.
