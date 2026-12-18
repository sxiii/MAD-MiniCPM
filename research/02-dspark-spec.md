# DSpark speculation for MiniCPM-V 4.7 35B A3B (Phase 4)

## 0. Measured acceptance on CPU (llama.cpp `--spec-type draft-dspark`, 2026-12-18)

llama.cpp supports this drafter natively (`src/models/dspark.cpp`,
`common/speculative.cpp`). Measured on CPU only (`-ngl 0`), IQ4_XS target +
`dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf` draft, greedy, `--spec-draft-n-max 14
--spec-draft-n-min 4`:

| prompt | tok/s (base) | tok/s (spec) | accepted/drafted | acc per position | mean len |
|---|---|---|---|---|---|
| "The capital of France is" | 14.4 | 36.3 | 145/184 (79%) | 1.0, 0.86, 0.79×4, 0.71×3, 0.64×5 | 11.4 |
| "Explain why the sky is blue…" | 14.8 | 11.6* | 114/605 (19%) | 0.83, 0.58, 0.44, 0.36, 0.34, 0.31, 0.27, 0.25, 0.22, 0.17×2, 0.15×3 | 5.0 |

\* the loss is the CPU draft cost (54 ms/round!), not the acceptance. On the GPU the
drafter is 0.4 GB / 5 layers / 15-token block — sub-millisecond — so the projection is:

- factual/copy content: ~11 committed / (verify+draft) ≈ 4-8× the 249 tok/s baseline
- weak-acceptance content: ~5 committed, still ≥ 1.5-2× if the verify pass is batched

Decision: build the GPU speculation. Conf-head gating (width choice / early stop) is a
later tuning knob.

## 1. Drafter architecture (`dflash` arch, finetune `35b-DSpark`, 62 tensors, Q8_0)

No own embedding / LM head (target's). No conv, no selector, no RNN (vs Qwen4 DFlash2).

- KV: `fc.weight [10240, 2048]` (Q8) maps the concat of the target layer inputs
  `[4, 12, 20, 28, 36]` (5 × 2048) → `enc.output_norm` → `inp_g`; per drafter layer
  `K = rope(k_norm(attn_k · inp_g))`, `V = attn_v · inp_g` (2 kv heads × 256),
  written into the drafter KV cache at the committed token's position (llama.cpp
  `graph_base::build_inject`).
- Block forward (15 tokens = anchor + 14 × mask 248076): input = target embd rows
  (no `dspark_mask_embd` in this file, no `tok_norm`). 5 layers, each:
  `attn_norm → q[2048→2048] k[2048→512] v[2048→512] → q/k rms-norm (256, per head)
  → rope(128 of 256 dims, sections [128,0,0,0], base 1e7) → attn (cache-aware,
  non-causal within the block; kq_scale 1/16) → out → residual → `ffn_norm →
  gate/up[6144]/down (silu) → residual`. Final `output_norm`.
- Logits: target LM head on all 15 columns, then the Markov head per position
  i (greedy chain, `sample_from_anchor=true` → slot 0 is the bonus anchor, unbiased):
  `markov = w1[:, prev_token]` (w1 `[256, 248144]` = R×V), `bias = w2 · markov`
  (w2 `[256, 248144]`, 67 MB Q8), `col = base_i + bias`; next prev = argmax(col).
- Confidence head: `conf = sigmoid(conf_proj · [embd_i ; markov] + b)`
  (conf_proj `[2304]` = 2048+256 rows, F16) — per-position acceptance estimate.

## 2. GPU design (MAD-MiniCPM)

Why parallel verification is mandatory: sequential verify (replay the 1-token graph
per proposal) costs k × 4 ms for k committed tokens — exactly the 249 tok/s baseline.
The win comes only from verifying the block in one batched target pass.

1. **Feature taps** in `MiniCpmDecoder::record_into`: after layer 3/11/19/27/35's
   final axpy, copy `res` (the next layer's input) into a 5×2048 f32 feature buffer.
   20 KB per step — free.
2. **Draft round** (one recorded command graph or a few):
   a. inject: `fc` matvec on the 5×2048 features (+enc norm), then per layer
      k/v matvecs + k-norm + rope-128 → write drafter KV cache (f32 or f16, ctx cells);
   b. block: 15 columns through the 5 drafter layers (matvec family with cols=15,
      small attn kernel over the drafter cache + block K/V, block-internal mask);
   c. head: existing mat-vec family on the target LM head with 15 columns;
   d. markov chain: 15 × (gather w1 col + w2 matvec + argmax) — small;
   e. conf: 15 × 2304-dot + sigmoid.
   Proposals: greedy argmax chain (temperature-0 serving first).
3. **Verify**: prefill-style pass of the K proposal columns (+1) through the target
   graph, warm-starting GDN states and KV at pos. Reuse `decode/prefill` machinery
   (chunked GDN delta, dense attention over cells ≤ pos). Find the first mismatch;
   commit the accepted prefix (K' tokens) and loop.
4. **Sampler**: greedy for now; conf-floor width gate as a tuning knob
   (M-later).

### Order of work
1. feature taps + capture test vs CPU trace (extend `step_trace` with the post-ffn
   residual, 5th slot);
2. CPU reference drafter (port `dspark.cpp` math) + parity vs llama.cpp proposals;
3. GPU drafter kernels (inject + block + markov);
4. verify pass integration + round driver; benchmark vs 249 tok/s.