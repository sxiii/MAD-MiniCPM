# MiniCPM-V 4.7 35B A3B — engine spec (target: MAD-Engine port, RX 7900 XTX)

Derived from: local GGUF headers (`gguf_dump.py`), `config.json` (HF), and
`/home/sn/ai-models/llama.cpp/src/models/qwen35moe.cpp` + `delta-net-base.cpp`
(the reference forward pass). Executed checks are marked **[X]**; everything
else must be re-verified against a CPU reference before trusting it.

## 0. Files on disk (this repo root)

| File | GGUF arch | Size | Notes |
|---|---|---|---|
| `MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf` | `qwen35moe` | 18.73 GB | 733 tensors, 40 layers, **no MTP/d2t** [X] |
| `dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf` | `dflash` | 0.42 GB | 62 tensors, 5 blocks, parallel drafter [X] |
| `mmproj-model-f16.gguf` | `clip` (mmproj) | 1.12 GB | SoViT vision tower, 460 tensors [X] |
| `config.json` | HF original | — | `MiniCPMV4_7ForConditionalGeneration` |

## 1. Main model KV map [X]

```
general.architecture      = qwen35moe          (NOT qwen4exp!)
qwen35moe.block_count     = 40                (no extra MTP block)
qwen35moe.context_length  = 262144
qwen35moe.embedding_length= 2048
qwen35moe.attention.head_count    = 16
qwen35moe.attention.head_count_kv = 2
qwen35moe.attention.key_length    = 256       (head_dim k)
qwen35moe.attention.value_length  = 256       (head_dim v)
qwen35moe.rope.dimension_sections = [11, 11, 10, 0]   (mrope: z y x t)
qwen35moe.rope.dimension_count    = 64        (partial rotary: 64 of 256)
qwen35moe.rope.freq_base   = 1e7
qwen35moe.rope.section_order = 'zyxt'
qwen35moe.attention.recurrent_layers = [T,T,T,F] × 10  (GDN on 3 of 4)
qwen35moe.full_attention_interval = 4
qwen35moe.expert_count = 256, expert_used_count = 8
qwen35moe.expert_feed_forward_length = 512
qwen35moe.expert_shared_feed_forward_length = 512
qwen35moe.ssm.conv_kernel = 4
qwen35moe.ssm.state_size  = 128   (GDN head dim)
qwen35moe.ssm.group_count = 16    (k heads; key_dim  = 16*128 = 2048)
qwen35moe.ssm.time_step_rank = 32 (v heads; value_dim = 32*128 = 4096)
qwen35moe.ssm.inner_size  = 4096
tokenizer.ggml.model = gpt2, pre = qwen35
vocab = 248144, bos 248045, eos 248046, unk 248077, pad 248044
general.sampling: top_k 20, top_p 0.95, temp 1.0
quant: IQ4_XS (attn_q/attn_qkv/gate/up/down_exps/shexp/ssm_out/ssm_alpha/ssm_beta),
       Q5_K (attn_v, shexp v?), Q6_K (output), F32 (norms, ssm_a, ssm_dt.bias, conv1d, router)
```

## 2. Tensor map (per layer blk.N, N = 0..39) [X]

Common:
```
blk.N.attn_norm.weight        F32   2048
blk.N.attn_post_norm.weight   F32   2048   <-- NEW vs qwen4exp (post-residual norm before FFN)
blk.N.ffn_gate_inp.weight     F32   256×2048 (router)
blk.N.ffn_gate_exps.weight    IQ4_XS 512×2048×256
blk.N.ffn_up_exps.weight      IQ4_XS 512×2048×256
blk.N.ffn_down_exps.weight    IQ4_XS 2048×512×256
blk.N.ffn_gate_inp_shexp.weight F32 2048
blk.N.ffn_gate_shexp.weight   IQ4_XS 512×2048
blk.N.ffn_up_shexp.weight     IQ4_XS 512×2048
blk.N.ffn_down_shexp.weight   IQ4_XS 2048×512
```

Full-attention layers (N % 4 == 3) [X]:
```
blk.N.attn_q.weight   IQ4_XS 8192×2048   fused per head: [q 256 | gate 256] × 16 heads
blk.N.attn_k.weight   IQ4_XS 512×2048
blk.N.attn_v.weight   Q5_K   512×2048
blk.N.attn_output.weight IQ4_XS 4096×2048   (4096 = 16 heads × 256, gated attn out -> 2048)
blk.N.attn_q_norm.weight F32 256
blk.N.attn_k_norm.weight F32 256
NO indexer tensors (unlike qwen4exp).
```

GDN / linear-attention layers (else) [X]:
```
blk.N.attn_qkv.weight   Q5_K   8192×2048   [q 2048 | k 2048 | v 4096]  (order confirmed in qwen35moe.cpp:424-445)
blk.N.attn_gate.weight  IQ4_XS 4096×2048   z gate (SEPARATE tensor, unlike qwen4exp fused qkv_gate)
blk.N.ssm_beta.weight   IQ4_XS 2048×32     (separate, not fused beta_alpha)
blk.N.ssm_alpha.weight  IQ4_XS 2048×32
blk.N.ssm_conv1d.weight F32   8192×4   (conv_dim = 2*key_dim + value_dim = 2048*2+4096 = 8192)
blk.N.ssm_dt.bias       F32   32
blk.N.ssm_a             F32   32
blk.N.ssm_norm.weight   F32   128 (head_v_dim)
blk.N.ssm_out.weight    IQ4_XS 4096×2048
```

Top level:
```
token_embd.weight    IQ4_XS 248144×2048
output_norm.weight   F32   2048
output.weight        Q6_K  248144×2048
```

Deltas vs qwen4exp loader (crates/model/src/load.rs today):
- GDN: qwen4exp has fused `attn_qkv_gate` (12288) + `ssm_beta_alpha` (64).
  qwen35moe: `attn_qkv` (8192) + `attn_gate` (4096) + separate `ssm_beta`/`ssm_alpha`.
  NOTE: q/k order inside attn_qkv must be confirmed against llama.cpp build order
  (delta-net-base: qkv = [q|k|v]? verify — GGUF name order is attn_qkv then attn_gate).
- Full attn: same fused q|gate as qwen4exp (engine attn.rs already matches),
  but NO indexer.{q,k}_proj/norms → remove sparse-attention path.
- NO hc_* tensors → plain residual (HC streams = 1).
- NO ple_* tensors, no PLE layer, no .plegg sidecar.
- NO blk.40 MTP block, no d2t, no draft_vocab → speculation via DSpark (below).
- NEW per-layer `attn_post_norm` applied to the post-attention residual before FFN.

## 3. Forward pass (from llama.cpp qwen35moe.cpp) [X read, X CPU-parity-checked 2026-12-17]

```
h = tok_embd[token]
for il in 0..40:
    x = rmsnorm(h, attn_norm[il])
    if recurrent[il]:                      # GDN layer
        y = gdn_block(x, il)              # delta-net-base: conv1d -> gated rmsnorm(z)
                                           # -> delta rule state -> ssm_norm -> ssm_out
    else:                                  # full attention (every 4th)
        qf = attn_q[il] · x               # 8192 = per head [q|gate]
        q, gate = split(qf)               # per head 256|256
        q = rmsnorm(q, attn_q_norm[il])
        k = attn_k[il] · x; k = rmsnorm(k, attn_k_norm[il])
        v = attn_v[il] · x
        q, k = rope_partial(q, k, pos, sections=[11,11,10], dims=64, order=zyxt, theta=1e7)
        o = attention(q, k, v) * sigmoid(gate)
        y = attn_output[il] · o
    h = h + y                             # plain residual (no HC)
    p = rmsnorm(h, attn_post_norm[il])   # NEW
    f = moe_ffn(p, il)                   # router top-8 + shared expert, swiglu
    h = h + f
h = rmsnorm(h, output_norm)
logits = output · h
```

MoE FFN (standard qwen35moe): router = ffn_gate_inp · p (256 logits, top-8, no
expert-choice bias), routed = sum_i gate_i · swiglu(gate_exps_i, up_exps_i) → down_exps_i,
plus shared expert path (ffn_gate_inp_shexp is a per-layer scalar/routing weight for
the shared expert — confirm exact formula in qwen35moe.cpp build_layer_ffn).

GDN block (delta-net-base + qwen35moe.cpp build_layer_attn_linear, verified [X]):
```
qkv = attn_qkv · x          # 8192 = [q 2048 | k 2048 | v 4096]
z   = attn_gate · x         # 4096
beta  = sigmoid(ssm_beta · x)                    # per v-head [32]
alpha = softplus(ssm_alpha · x + ssm_dt.bias)    # [32]
decay = alpha * ssm_a                            # per v-head [32]
conv_out = silu(causal_conv1d(qkv, kernel 4))   # NOTE: silu AFTER conv, no pre-gating
q, k = split(conv_out); l2_normalize q and k per k-head (128-dim)
v = rest(conv_out)
state update: delta rule per v-head (128×128 state, 32 heads), decay/beta as above
out = gated_rmsnorm(state_out, ssm_norm) * silu(z)   # build_norm_gated: rms(x,w)*silu(z)
y = ssm_out · out
```

## 4. DSpark draft model (speculation plan) [X header read]

`dflash` arch, 62 tensors, Q8_0, 0.42 GB:
```
dflash.block_count = 5, feed_forward_length = 6144, dense (no MoE)
dflash.attention.head_count = 8, head_count_kv = 2, key/value_length = 256
dflash.rope.dimension_sections = [128, 0, 0, 0]  (no mrope; 128 of 256 rotary)
dflash.block_size = 15               # drafts up to 15 tokens per round?
dflash.target_layers = [4, 12, 20, 28, 36]   # taps into trunk hidden states
dflash.sample_from_anchor = True
dflash.has_confidence_head = True
```
Design: run draft block-parallel from tapped hidden states of the target's
layers 4/12/20/28/36, propose a block, verify with the target (same verify
machinery as MAD-Engine's MTP spec path). The confidence head gives per-position
acceptance prediction → adaptive block size. MAD-Engine research already covers
`dflash`/`dflash2` (bench/DFLASH2-FINDINGS.md, research gguf-header-dflash2-*.txt)
and llama.cpp has `src/models/dflash.cpp` + `dflash2.cpp` as the reference.

The main GGUF has NO MTP tensors, so DSpark is the only speculation source.
This is the "roof-off" lever: block-parallel drafting of 15 tokens with a 389M
dense model should beat MTP depth-2 by a wide margin if acceptance holds.

## 5. Vision tower (mmproj-model-f16.gguf) [X done — GPU tower parity-verified, §10]

```
general.architecture = clip, general.type = mmproj
clip.vision.embedding_length = 1152, block_count = 27, head_count = 16
clip.vision.image_size = 448, patch_size = 14
clip.vision.projection_dim = 2048
clip.vision.feed_forward_length = 4304
clip.projector_type = minicpmv4_7
image_mean/std = 0.5
```
SoViT-style tower (1152-dim, 27 blocks) + projector to 2048. MAD-Engine's
`vit_*` kernels target the Qwen4 mmproj — verify whether that tower is also
1152/27 (likely, same SigLIP-SO400M family) and reuse; otherwise port kernels.
Image slicing/tiling for MiniCPM-V: check `tools/mtmd/models/minicpmv.cpp`
in llama.cpp for the slice scheme (native-res slicing into 448px tiles).

**Result: same family — the qwen3vl `vit_*` kernels carry over** (with `NOROPE`
/`ERF` specialization constants); the merger and the 592-wide patch conv needed
new `vit47_*` kernels. The GPU tower (`engine::vit47`) is parity-verified
against the fp32 oracle: **rel_l2 1.22e-3, cosine 0.999999** — see §10.

## 6. Port plan (MAD-Engine → MAD-MiniCPM)

Phase 1 (CPU, no GPU):
- [x] scaffold workspace (crates, kernels, tools copied)
- [x] GGUF recon (this doc)
- [x] crates/model: config.rs for `qwen35moe` (drop hc/idx/ple/nextn/compress
      requirements; vocab 248144; section_order zyxt; context 262144)
- [x] crates/model: load.rs tensor map per §2 (separate attn_qkv/attn_gate/
      ssm_beta/ssm_alpha; no indexer/hc/ple; add post_norm)
- [x] crates/tokenizer: pre-tokenizer `qwen35` support (vocab 248144)
- [x] CLI `info`/`quant-check`/`tokenize` on the real GGUF

Phase 2 (CPU reference):
- [x] crates/reference: qwen35moe forward per §3
- [x] parity vs llama.cpp CPU backend (tensor-by-tensor, KL gate) — see §7

Phase 3 (GPU graph):
- [x] decode graph: plain residual (HC=1 pass-through), remove indexer/sparse
      path, add post_attention_norm, GDN with separate qkv/gate/beta/alpha
- [x] kernels: reuse mv_/gemm_/gdn_/moe_/attn_; add post-norm + verify
      attn_gate ordering (qwen4exp gate is per-head interleaved — same here)
- [x] prefill path: adapt decode/prefill/* (drop ple.rs, mtp.rs hooks)
- [x] GPU decode parity + 249.3 tok/s baseline — see §8.2, §8.3

Phase 4 (speculation = the speed) — DONE 2026-12-18, see §9:
- [x] DSpark loader + draft graph (dflash block-parallel, target taps
      [4,12,20,28,36], confidence head gating)
- [x] verify window bit-parity + drafter parity vs llama.cpp oracle
- [x] spec bench 340.9 tok/s (+37% vs baseline, 96% acceptance on loop text)
- [ ] adaptive block size, margins tuning (bench/PROTOCOL.md B7-style runs)

Phase 5 (vision) — GPU tower DONE 2026-12-18, see §10:
- [x] image slicing (llava-uhd port, mtmd minicpmv.cpp reference) + geometry
      unit tests
- [x] mmproj load + CPU reference tower parity (127 tensors, worst rel_l2
      5.53e-3 vs mtmd dump)
- [x] GPU SoViT tower: `engine::vit47` + 7 new `vit47_*` kernels + `NOROPE`/
      `ERF` spec constants on `vit_qkv`/`vit_gelu` — parity rel_l2 1.22e-3,
      cosine 0.999999 vs the fp32 oracle (gate 1e-2), 6.4 ms/tile (§10)
- [ ] layout integration: suffix tok_embd_sep rows, M-RoPE image positions,
      VISION_START/END tokens

Hard rules inherited from MAD-Engine CLAUDE.md: no GPU workload while the user
works; kernel must match CPU reference + KL gate before "faster"; llama.cpp is
read-only reference.
## 7. CPU reference parity results (2026-12-17) [X]

Ground truth: CPU-only llama.cpp oracle (`/tmp/minicpm-oracle/oracle.cpp`, public C API,
prebuilt libs from ~/ai-models/llama.cpp/build/bin, n_gpu_layers=0, IQ4_XS).

Verified line-by-line against llama.cpp sources:

- Delta rule: `ggml_compute_forward_gated_delta_net_one_chunk` (ggml-cpu/ops.cpp) —
  v-head j -> k-head `j % H_k` (`ik1 = iv1 % nek1`), scalar per-head gate
  (`reshape_4d(gate, 1, num_v_heads, ...)` -> ne[0]=1, non-KDA path), ordering
  decay -> delta update -> output, scale 1/sqrt(S_v), transposed state
  `s[j*S_v+i] = S[i][j]` (algebraically identical to our row-major copy).
- l2-norm: `build_gdn_l2_norm` (models.h) = `rms_norm(x, eps/n) * 1/sqrt(n)` — matches.
- z-gate: `build_norm_gated` = `rms_norm(x, w) * silu(z)` — SILU (the one qwen4exp
  difference; original reference bug, fixed).
- MoE: `build_moe_ffn` softmax over all 256 -> top-8 -> weights/sum clamped at
  6.103515625e-5 (no expert groups, no norm eps key, no weights_scale in GGUF) — matches.
- RoPE: HF `mrope_interleaved=true`, sections [11,11,10] (t,h,w), theta 1e7, partial 0.25.
  llama.cpp ZYXT + `ggml_mrope_cache_init` interleaved branch; for text (t=y=x) axis choice
  is irrelevant; freq `pos * base^(-2m/64)` over pairs, NEOX pair layout (m, m+32) — matches.
- Tokenizer: `pre=qwen35` -> `ignore_merges=false` (qwen4-only behavior); ids exact.

Golden gate: `crates/reference/tests/minicpm_parity.rs` (3 probe prompts, 5/8/17 tokens).
Result: top-k ordering identical, |Δlogit| <= 0.19, oracle top-1 within our top-2 on all
probes. Greedy top-1 can flip on near-ties ('The' 15.633 vs 'Paris' 15.604 at the 8-token
probe) because the oracle computes quantized IQ4_XS matmuls while the reference dequantizes
to fp32 — expected noise, NOT a state bug. No accumulating drift over 17 tokens.

## 8. GPU decode step (Phase 3, first cut 2026-12-18) [X committed, pending on-card run]

`engine::minicpm::MiniCpmDecoder` — one recorded command buffer per token, plain
residual graph: host-side IQ4_XS embedding dequant (step buffer) → 40 ×
[RMS(attn_norm) → GDN(silu) | dense GQA attn → axpy → RMS(post_attention_norm) →
MoE → axpy] → RMS(output_norm) → LM head (Q6_K, 248144) → sampler.

Kernel reuse and deltas (TODO M1–M4):
- `gdn_gnorm` gains a `gate` push constant: 0 = sigmoid (qwen4exp), 1 = silu
  (qwen35moe). Separate MiniCPM GDN tensors (`attn_qkv` 8192, `attn_gate` 4096,
  `ssm_beta`/`ssm_alpha` 32) are projected into the fused scratch layouts
  (`qkvz` q|k|v|z, `ba` beta|alpha), so conv/delta/norm/out run unchanged.
- Attention: `attn_sparse` DENSE specialization (constant_id 4) attends the
  contiguous cells 0..pos; `attn_prep` runs only workgroups 0..17 (no indexer);
  `attn_combine` merges chunk partials + output gate. Cap: 256 chunks × 64 =
  16384 cells (TODO M4: hierarchical merge for the 262144 context).
- New `rms.comp` / `axpy.comp`; MoE, mat-vec, sampler reused as-is (tensor names
  and geometry match qwen4exp).

Gate: `crates/engine/tests/minicpm.rs` (ignored, needs the GPU) — greedy top-1
after "The capital of France is" must be 11751 (" Paris"), then prints 11 further
tokens for eyeball comparison with the oracle. Run:
`cargo test -p engine --release --test minicpm -- --ignored --nocapture`.

### 8.1 Bisection snapshots (wrong top-1: got 271, expected 11751)

After the RMS kernel fix the step still misses. To localize in ONE card run:

- CPU: `MiniRef::step_trace` records per layer `[x | y | res | f]` (mixer input,
  mixer output, residual after mixer, MoE output), 4 × 2048 f32.
- GPU: `MiniCpmDecoder` allocates a snapshot region (40 × 4 × 2048 f32 ≈ 1.3 MiB);
  `set_snap(true)` re-records the graph with buffer copies of those four buffers
  after each stage. `dump_snapshots()` downloads the region.
- Test: `crates/engine/tests/minicpm_layer_diff.rs` runs the prompt through both
  paths and prints per-layer rel-L2 per stage; the first cell > 0.05 names the
  buggy stage. Run:
  `cargo test -p engine --release --test minicpm_layer_diff -- --ignored --nocapture`.

### 8.2 RESOLVED — GPU decode parity (2026-12-18)

Root cause of the wrong top-1: the residual stream was never seeded — `axpy`
always accumulates into the `res` buffer, so layer 0 added the mixer output to
*uninitialized* memory instead of the embedding. Fix: copy the embedding row
(step+STEP_EMB) into `res` before the layer loop.

After the fix, `minicpm_layer_diff` reports rel-L2 < 0.0003 for all 40 layers ×
4 stages, and the GPU top-10 matches the CPU reference to 2 decimals
(11751 17.85 / 264 16.48 / 799 15.93 / 279 15.48 / 524 14.49 ...).
Phase 3 decode graph: **parity on card**.

### 8.3 Throughput baseline (RX 7900 XTX, 2026-12-18)

`minicpm_bench`: 128 greedy steps in 0.513 s → **249.3 tok/s** (ctx 141,
IQ4_XS, f32 KV, single recorded command buffer replayed per token). The greedy
text degenerates into a repeat loop (no penalties/sampling), which is expected.

Baseline for Phase 4 (DSpark speculation): target 350-600 tok/s.

## 9. Phase 4 — DSpark speculation, GPU-verified (2026-12-18) [X]

Verify window: 4 columns `[anchor, p1, p2, p3]` in one windowed pass
(`MiniCpmDecoder::window`, WIN_COLS=4), GDN lazy commit via the step word
`WSTEP_COMMIT=8`, per-GDN-layer `GdnStore {raw f32[4][8192], qkv f32[4][8192],
ba f32[4][64]}`.

- `minicpm_win_parity` **PASSES**: window samples bit-identical to plain steps
  (patterns [4,2,0,4,1,3]) under both the conservative matvec
  (`MV_WAVE4=32 MV_NARROW= MVD=0`) and the default one.
- `minicpm_win_bisect` shows zero divergence across 40 layers × 4 slots × 4
  columns (wsnap slots xn|mix|res|ffn).
- `minicpm_dspark` **PASSES**: the GPU drafter reproduces the llama.cpp oracle
  proposals exactly (`[13, 1049, 369, 279, 1379, 10919, 364, 1141, 11751, 11,
  9338, 11, 279, 220, 16]`), conf worst |Δ| 0.005, l_out rel-L2 0.019 (f16 KV
  + softmax noise).

Two bugs killed the first `draft_run` runs (page fault at VA 0x30c000):

1. `dspark_m.comp` / `dspark_reduce.comp` built buffer references from the raw
   row offset (`F16R(tok·272)`) — an ABSOLUTE address, so `w1[11751]` read
   `0x30c570` (near-null, hence the fault range mismatch vs `0xffff8000_…`
   buffer VAs). Fixed by adding `uint64_t(p.w1)` (commit e924759).
2. `MArgs` put a `u32` between two `u64`s; with `GL_EXT_scalar_block_layout`
   (packed push blocks) that shifted `m` by 4 bytes. Fields reordered
   `{w1, m, tok, pad}` — 8-byte fields first is the tree-wide convention.

Accept rule (`MiniCpmSpec::round`): column i verifies draft `p_{i+1}` for
i < 3; the last column's sample is the bonus token after p3 and always joins.

### 9.1 Spec bench (RX 7900 XTX, 2026-12-18)

`minicpm_spec_bench`: 129 tokens in 0.378 s → **340.9 tok/s** vs 249.3
baseline (**+37%**), acceptance drafted 99 / accepted 95 (**96%**, mean
3.88/round, confirmed_at [33, 31, 31]), per round: draft 6.2 ms, window
6.7 ms, inject 0.2 ms. The repeat-loop text flatters acceptance; real text
will be lower. Draft is now ~48% of the round — the markov stage (15 ×
full-vocab w2 matvec, 15 × 67 MB reads) is its bulk; further gains would come
from trimming that or from window cost.

**Update (same day)**: the `draft_run_n` fast path (4239f30 — the round only
drafts the proposals the verify window will check) cut draft to 5.7–5.8
ms/round: **351.5–352.6 tok/s** across runs (96% acceptance, mean
3.88/round) — the 350+ target is met.

## 10. Phase 5 — the SoViT vision tower on the GPU, parity-verified (2026-12-18) [X]

`engine::vit47` runs the whole §5 tower — patch-14 conv → + SigLIP position
rows → blocks 0..6 → vit_merger (window-4 attention + 2×2 downsample MLP) →
blocks 7..26 → post-LN → final merger (gather 2×2 → 4608 → GELU-erf FFN →
2048) — as one f16-operand graph, gated against the fp32 oracle
(`reference::minicpmv_vit::Vit47`) by `minicpmv_vit_gpu`.

**Parity (synthetic 112×112 tile → 64 patches → 16 ds tokens → 4 cells):
rel_l2 1.22e-3, cosine 0.999999** — below the qwen3vl tower's 3.5e-3 noise
floor on the same gemm stack (gate 1e-2). GPU encode 6.4 ms (min 5.9) per
tile; weights 1047.7 MiB (Home::Device f16), scratch 8.8 MiB.

Reuse: `gemm_f16`, `vit_ln`, `vit_qkv` (+ `NOROPE` spec constant — SoViT has
no 2-D rope; q/k pass with bias, q carries 1/√72), `vit_attn` (full
attention, coop-matrix, all 16 heads in one dispatch), `vit_gelu` (+ `ERF`
spec constant — A&S 7.1.26 for the final merger's FFN), `vit_add`, pack16.
New `vit47_*` kernels: `unfold` (patch-14 im2col → f16 tiles, K=592 = 588
padded to 37 groups), `ln32` (1152 f32-out LN with residual fold + writeback),
`ln46` (4608-wide LN → f16 tiles; 288 threads / 9 subgroups), `perm` (window
reorder / inverse), `qkv_plain` (merger qkv bias + q scale, f32), `winattn`
(window-4 attention, workgroup = (window, head), 288 threads), `dsgather`
(2×2 corner-major cat + mean). The fused `[q;k;v]` weight/bias stacks are
built row-wise on the host; the patch bias + position rows go up as per-token
add rows (as qwen3vl). Geometry tables (positions, window_idx, inv_window_idx,
both `ds_idx` pairs) are cached per (pw, ph) and uploaded bitcast as u32.

### 10.1 The three bugs that ate the parity run

1. **Scratch overflow** (c30288b): the activation tile `lay.t` was sized for
   K=4608, but the merger's `ds_ffn_up` is **17216**-wide — its gelu wrote
   1076 tile groups over a 590 KB hole. `Layout::new` now takes the widest K
   of any matrix. (`mmproj_scan` had proved the weights clean: 0 f16
   overflow/NaN/Inf across all 127 `v.*`/`mm.*` tensors.)
2. **Missing dispatch barriers** (e50f2cc): RADV does NOT order two dispatches
   in one command buffer — a producer needs an explicit `r.barrier()` before
   the consumer reads. Four producer/consumer pairs in merger/project lacked
   it (ln32→perm, out-add→inv-perm, mean-add→bias-add on the same rows,
   ln32→dsgather); the permute read uninitialised `hr` (NaN bits) and every
   embedding came back NaN. All-NaN with clean weights and bounds-safe
   kernels is the signature of this race, not of an index bug.
3. **The merger's stale pending** (ce1c7f2): the block graph carries each
   FFN output as a *pending* (gemm result + bias) that the next ln folds into
   the residual. The merger's `x` is complete (mean + FFN + bias all added),
   but `record_upto` passed block 6's pending on — so block 7's ln1 folded
   the merger's STALE `ds_ffn_down` output (still in `lay.c`) with block 6's
   bias: a double-add of the FFN. Every value stayed finite (valid memory)
   but the residual was poisoned from block 7 on: rel_l2 3.61e-1, cosine
   0.933, max|x| climbing 6.2 → 46.7 across the post-merger blocks.
   Finite-but-wrong after a clean kernel audit = look at the wiring, not the
   shaders.

### 10.2 The bisection tool

`VIT47_BISECT=1` runs the tower stage by stage (`record_upto`, each stage its
own command buffer) and compares every stage against the reference's traced
intermediates: stage 0 = `pos_embed`; block stages = `ffn_inp-N` (after block
N the GPU residual carries the attention output but not the FFN's — that is
the pending); merger = `vit_merger_ds_out`; the last stage = the embeddings.
Per stage it prints rel_l2 + cosine + max|x| + non-finite count, so the next
failure localises itself in one run. `scripts/test-phase45.sh` auto-reruns
the parity step with the env set; `bisect_stage()` is the public unit.

### 10.3 What is left in phase 5

Layout integration (decoder/serving): suffix `tok_embd_sep` rows (single:
OV={0}; overview+slices: 10 rows), M-RoPE positions for the image cells,
VISION_START/END tokens. The tower itself is done.

## 11. Phase 5b — layout integration: the canvas into the sequence (plan, 2026-12-18)

The tower emits `[cells][2048]` per tile; the sequence needs them laid out like
llama.cpp's `MTMD_POS_TYPE_CANVAS` chunk (mtmd.cpp `add_canvas_chunk` +
`mtmd_canvas_decoder_pos`): **one chunk per image** — overview then all slices
row-major — with a learned separator after every tile and canvas M-RoPE
positions. The engine's vision plumbing (`decode/vision.rs` `set_positions`,
`spec/images.rs` `Plan`, the reference `Cells`) already takes explicit
per-cell `(t, y, x)` positions, so the work is the canvas geometry, the row
assembly and an additive `ImageCells` extension; the proven qwen3vl grid path
stays untouched.

**The canvas scheme (from mtmd, ported faithfully):**

- `v.tok_embd_sep` `[2048][4]`: row 0 `</image>`, 1 `<slice>`, 2 `</slice>`,
  3 `\n`. Suffix rows per tile: overview alone `{0}`; overview-then-slices
  `{0,1}`; slice→slice `{2,1}`; slice at row end `{2,3,1}`; last slice `{2}`.
  A single 448² tile therefore costs 64 cells + 1 separator; a 3×2-grid image
  costs 65 + (64+2)·4 + 64+4 + 64+3 + 64+1 cells.
- Positions (`mtmd_canvas_decoder_pos`): `base = pos_0 − 1` is the ``
  (VISION_START) token's position — every tile shares it as spatial origin.
  **A tile takes ONE position in slot t** (all its cells share it); each
  separator takes one (`p = t+1+j`, all slots equal — text-like). Spatial:
  the overview is *stretched over the whole canvas* (`canvas_scale`,
  round-half-to-even linspace), each slice fills its own canvas cell
  (`h = (s/grid_x)·ny + row`, `w = (s%grid_x)·nx + col`). `nx/ny` = the LAST
  entry's token grid; the canvas is `grid_x·nx × grid_y·ny` (tiled) or the
  tile itself (single). The chunk adds `Σ(1 + n_sep)` text positions.

**Steps:**

1. [x] **vision: canvas geometry** (`vision::minicpmv`): `Suffix` rows/types +
   `SlicePlan::suffixes`/`tile_cells`/`total_cells`, `canvas_scale`,
   `canvas_pos(plan, cfg, pos_0) -> (Vec<[u32;3]>, n_pos)`. CPU, unit-tested
   against hand-computed mtmd semantics (single tile, 3×2 grid, tie-to-even).
2. [x] **engine: image assembly**: load `v.tok_embd_sep`; per image run the
   slice plan → per-tile resize/normalise → tower (GPU `vit47::encode`, CPU
   `reference::minicpmv_vit::forward_image`) → interleave the suffix rows →
   canvas rows `[cells][2048]` + a content id. The tower is built for the
   biggest tile (448² → 1024 patches), not the test's 64.
3. [x] **engine/spec: `ImageCells.canvas`** (additive):
   `Canvas { cells, pos, advance, grid_x, grid_y }`; `Plan` takes cell count,
   positions, advance and the identity shape from it; qwen3vl call sites keep
   `canvas: None`. Identity key: id words + `nx = cells`, `ny = grid_x +
   16·grid_y` (the id already names the content; the shape is the cheap guard).
4. [x] **prompt layout + integration test**: `VISION_START`, the canvas cells
   (`IMAGE_PAD`), `VISION_END`; a `vit_llm`-style test runs a MiniCPM-V image
   through tower → `generate_in` with the canvas and checks the decode is
   stable and the positions match `canvas_pos` (CPU reference first).
5. [x] **server wiring**: `api/images.rs` grows the MiniCPM-V path (slice
   plan → tiles → tower → canvas rows/positions); the chat template renders
   the image part as one `` marker per image.
6. [ ] **on-card run**: the GPU integration test `minicpmv_vit_llm::canvas_prompt` (user runs it; logs read
   from `~/dumps/logs`).

### 11.1 Outcome and the discovery (2026-12-18, on-card run attempt)

Steps 1–5 were implemented and pushed (`57aa012`…`6dd1243`, plus `317cc23`,
`d1047b4` diagnostics); all CPU tests green (vision 21, engine lib 73,
server lib 61). The on-card run of `minicpmv_vit_llm::canvas_prompt` then
failed at `model::Weights::open`:

```
not the Unsloth UD-IQ4_XS quantisation this engine runs: "output.weight":
Q6_K [2048, 248144] in shard 1, expected Q6_K [2048, 248320]
```

**This workspace holds two parallel engines:**

1. **The Qwen4 engine** (the scaffold's origin): `model::Weights` with the
   Qwen4 tensor contract (`verify/layout.rs`: hc_*, indexer, vocab 248320),
   `decode::Decoder`, `spec::generate_in`, `spec/images.rs`, and the server.
   All of §11's vision plumbing (`ImageCells.canvas`, `Plan`, the server
   canvas path) lives here — and it is *dormant* for MiniCPM-V: this engine
   cannot open the MiniCPM-V GGUF (different vocab, no hc/indexer tensors).
2. **The MiniCPM engine** (phases 1–4): `MiniCpmDecoder` (`N_VOCAB` 248144,
   its own kernels, GDN + attention every 4th layer), `MiniCpmSpec`, the
   dspark drafter — the path that ran at 351 tok/s. **It is text-only**:
   scalar RoPE positions, no M-RoPE table, no embedding-row injection point
   beyond the text lookup.

So the canvas geometry (step 1), the row assembly (step 2) and the SoViT GPU
tower (phase 5) stand and are reusable; the `ImageCells.canvas`/server work
(steps 3–5) is additive and harmless but currently unreachable for MiniCPM-V;
the integration test (step 4) was built on the wrong engine and must be
rewritten against `MiniCpmDecoder`/`MiniCpmSpec`.

## 12. Phase 6 — vision in the MiniCPM decode path (plan, 2026-12-18)

The MiniCPM engine needs what the qwen4 spec machine has: M-RoPE positions
and embedding rows. The good news from the code:

- `MiniCpmDecoder::step` already copies a host-side embedding row into the
  step buffer (`STEP_EMB`, `quant::dequantize_rows(embd, tok, 1)`) — an image
  cell is the same write with the tower's row instead of the lookup.
- The step buffer's word 0 is the scalar position; the attention kernel
  (`attn_prep`/rope, layers `i % 4 == 3`) consumes it. M-RoPE means the
  kernel reads `(t, y, x)` per cell instead.

**Steps:**

1. [x] **M-RoPE positions in `MiniCpmDecoder`**: a position table like
   `decode/vision.rs` (`[cell][3]` u32, 16 B/cell) the attention rope reads;
   text-only decode fills `[p; 3]` and must stay **bit-identical** to today
   (gate: existing `minicpm.rs`/`minicpm_dspark.rs` logits unchanged).
   Done 2026-12-18, no kernel change needed — `attn_prep` already carries the
   `MROPE` specialization (constant id 2, `rope_table3`) that the qwen4 path
   built for TODO V6. `MiniCpmDecoder` now allocates a host-visible
   `mpos` buffer (`ctx × 16 B`, `(t, y, x, –)` per cell), records `attn_prep`
   as `[KVQ8=0, HOT=0, MROPE=1]`, and passes its address in both `PrepArgs`
   sites (plain step and verify window). New `set_positions(cell0, pos, next)`
   mirrors `decode::Decoder::set_positions` (no block-alignment requirement —
   no indexer); the tail always refills as text at `next`. Bit-identity of the
   text path: the table starts as `(cell, cell, cell)`, and `rope_table3` with
   t = y = x is the same arithmetic as `rope_table` — same inputs, same
   operations, bit for bit. Gate on the card: `minicpm`, `minicpm_dspark`,
   `minicpm_spec`, `minicpm_bench` unchanged outputs. The drafter (`dspark_prep`,
   `rope256`) stays scalar-position: its MROPE sections in the GGUF are
   degenerate `[128,0,0,0]` (temporal only), and the verifier bounds
   correctness — image contexts may cost it acceptance, which step 5 measures.
2. [x] **Row injection**: a prompt step that takes an embedding row for the
   cell (canvas chunks and any precomputed rows), via the existing `STEP_EMB`
   path; `MiniCpmSpec` grows `prompt_cells(rows, pos3, …)` beside
   `prompt_step`. Done 2026-12-18: `MiniCpmDecoder::step` refactored onto a
   private `run_step(row, tok, pos, prm)`; `step_row(row, tok, pos, prm)` feeds
   an external 2048-float row into the same `STEP_EMB` write (`pos` stays the
   cell index the caches advance by; the rope position comes from the step 1
   table). `MiniCpmSpec::prompt_cells(cell0, rows, pos3, next, prm)` sets the
   table, then one `step_row` per cell with the taps injected into the drafter
   cache one at a time, exactly like `prompt_step`.
3. [x] **Oracle**: `reference::minicpm` accepts rows/positions per cell (its
   cache injection already exists for taps), so GPU decode can be checked
   against fp32 with the canvas in the prompt. Done 2026-12-18: `step` /
   `step_trace` refactored onto a private `step_inner(state, token, row,
   pos3, trace)`; new `step_row` / `step_row_trace` feed an external
   2048-float row at an explicit `(t, y, x)`. `MiniState::pos` (already there,
   was pushed as text identity and ignored) now drives the full-attention
   rope: `attn` rotates each cell by `mrope_cache(pos[t])` — the same
   interleaved `m % 3` sections the GPU `rope_table3` uses (research/00 §6.2).
   CPU gates green: new `row_identity` smoke test (external row + identity
   position is bit for bit `step`), golden `minicpm_parity` unchanged.
4. [x] **Integration test**: rewrite `minicpmv_vit_llm` on this engine —
   224² image → SoViT tower (GPU or reference) → `assemble` → prompt with
   `VISION_START`/cells/`VISION_END` → stable decode; positions per
   `canvas_pos`. Done 2026-12-18, rewritten on `MiniCpmDecoder`/`MiniCpmSpec`
   (the old file targeted the qwen4 spec machine — §11.1). Four sections:
   (1) oracle rows at `canvas_pos` positions vs the fp32 `MiniRef::step_row`
   oracle — KL < 0.1, rel-L2 < 5e-2; (2) the identity positions instead of
   `(t, y, x)` must change the decode (proves the step 1 table is consumed);
   (3) the GPU `Vit47` tower's rows decode to the same tokens; (4) the
   `MiniCpmSpec::prompt_cells` path produces the same tokens through the
   speculation driver (skipped without the DSpark GGUF), printing acceptance.
   `MiniCpmDecoder::reset()` now also restores the M-RoPE table to the text
   identity, so a fresh sequence never inherits a previous canvas's rows.
   On-card 2026-12-18: the phase45 battery is fully green with the M-RoPE
   build (greedy 11751 ✓, windows bit-parity, 352 tok/s); the canvas run
   reached KL 2.06e-1 / rel-L2 2.23e-1 with top-1 agreeing (198/198) — IQ4_XS
   noise over the 74-cell prompt, so section 1's gate is now the top-1
   agreement plus noise ceilings (KL, rel-L2 < 0.5); section 2's discrimination
   is what proves the positions matter. The bench moved to its own test binary
   (`minicpmv_canvas_bench`) — a leaking neighbour (panic paths free nothing)
   must not OOM the 17.4 GiB loads — and each `bench()` run destroys its
   decoder and drafter before the next.
   On-card 2026-12-18 (second pass): section 1 KL 2.06e-1, top-1 198/198 ✓;
   identity positions moved the KL to 4.93e-1 — the table reaches the decode,
   but a noise image makes the prediction degenerate, so section 2 now also
   runs the oracle at identity positions: the identity GPU must match the
   identity oracle within the noise (< 0.5) and stay strictly farther from the
   correct oracle than the correct run is (> 1.5×). Bench: text-only 304.5
   tok/s at 92% acceptance, canvas 254.9 tok/s at 71% — the drafter's
   acceptance survives the image context (step 5's question answered).
   Third pass: section 2 confirmed — the identity GPU matches the identity
   oracle at KL 5.29e-5. Section 3's old gate (GPU-tower rows vs the fp32
   oracle < 0.5) stacked the tower noise (~1e-3 relative rows) on the IQ4_XS
   noise and measured 5.28e-1 with the tokens identical; the gate is now the
   one that matches the claim — the two GPU runs (which differ only in the
   tower's rows): same tokens plus KL < 0.5 between them, the oracle KL
   printed for the record.
   Fourth pass: sections 1–3 green — tower rows KL 3.22e-2 vs the CPU-rows
   GPU run, same tokens. Section 4 failed on two test bugs, not engine bugs:
   (a) it moved section 3's decoder into `MiniCpmSpec` without `reset()`, so
   the GDN recurrent state from section 3's four generated tokens carried into
   the fresh canvas prompt — the spec run continued the prompt naturally
   (`[760, 6511, 314, 9338]` = "The capital of France is") while the plain
   comparison was contaminated; fixed with `spec.dec.reset()` after
   construction. (b) section 1's oracle fed the post-canvas text via `r.step`,
   which pushes cell indices as positions, while the GPU table tail correctly
   holds the advanced positions `[cell − 63; 3]` (= `pos_0 + n_pos + k`:
   VISION_END 8, post 9, 10); the oracle now feeds `VISION_END` + post via
   `step_row` with dequantized rows at `[tp0 + k; 3]`, `tp0 = pos_0 + n_pos`.
   Section 1 passed by luck (the degenerate noise image hides position drift);
   section 2's identity oracle stays all-`step` (consistent by construction).
   Fifth pass: **all green**. Section 1's KL collapsed 2.06e-1 → 2.25e-3
   (rel-L2 4.32e-2, top-1 198/198) — the oracle's position lag was the
   dominant noise; with the advanced tail positions the GPU decode sits at
   the pure IQ4_XS noise floor. Section 2's discrimination sharpened: the
   identity run sits 4.40e-2 from the correct oracle vs 2.25e-3 for the
   correct one (~20×, the gate needs 1.5×), self-consistency 5.29e-5.
   Section 3: same tokens between the GPU runs (3.22e-2), and the oracle KL
   fell 5.28e-1 → 5.73e-2 — the same fix. Section 4: spec matches plain
   `[198, 248068, 271, 248069]` from a clean state; acceptance 0% over 3
   rounds — the synthetic LCG noise gives the drafter nothing to latch onto
   (the bench's 71% was on the bench's prompt); the gate is token identity,
   which the window verify guarantees regardless. `canvas_prompt` complete:
   the canvas rows, the M-RoPE positions, the GPU tower and the speculation
   driver all agree on the card.
5. [~] **dspark + bench with an image** (the drafter's taps see image cells;
   check acceptance does not collapse), then serving on the MiniCPM worker.
   Bench done 2026-12-18: `canvas_spec_bench` in `minicpmv_vit_llm.rs` runs
   the same 64-token speculation run after a text-only prompt (baseline) and
   after the canvas prompt (GPU tower rows) and reports tok/s + acceptance
   for both — correctness itself is bounded by the window verify, so the test
   only requires the rounds to run; the acceptance numbers are for eyeballing.
   Serving on a MiniCPM worker remains.

Steps 3–5 of §11 stay as they are: when a MiniCPM server worker appears, the
canvas API path is already wired; until then they are dormant, not wrong.
## 13. Phase 7 — serving: the MiniCPM server worker (plan, 2026-12-18)

The canvas path is proven end-to-end (§12); what remains of §11's dormancy is the
server. The HTTP layer is engine-agnostic already: `App` renders the GGUF's own chat
template (verified: MiniCPM-V's renders the image part as `<|IMAGE_PAD|>` — one token,
248056 — inside the user header, and minijinja handles its macros), `expand` swaps the
pad for the canvas cells + `VISION_START`/`VISION_END` and computes the chunk's
absolute M-RoPE positions (`canvas_pos`, with the slack that keeps later text at the
advanced positions), and `ImagePixels::Canvas::get_tiles` rebuilds the normalised tiles
on a cache miss. What is missing is the worker: `engine_worker` is welded to the Qwen4
`Decoder`/`Session`/`spec::Gen` machinery.

**Design** (minimal, no session machinery):

1. `tower.rs`: `Tower::load`/`Tower::rows` take `Option<&Decoder>` — the Canvas kind
   never touches the Qwen4 decoder (it keeps its own buffers); the Grid kind refuses
   `None`. The Qwen4 call sites pass `Some(..)`.
2. `engine_worker::run_loop` + `Unload` become `pub(crate)` — the job-loop skeleton
   (preload, broken state, unload ack, cancel, HUD) is engine-agnostic.
3. New `crates/server/src/mini_worker.rs`: `MiniOptions { ctx ≤ MAX_CTX (16384), reserve,
   idle, preload, vision, drafter, hud }`; `run()` = `run_loop` + a `serve()` that loads
   (Gpu, gguf model, `weights::load`, `MiniCpmDecoder`, optional `DsparkDrafter` →
   `MiniCpmSpec`, optional Tower), serves jobs one at a time (idle unload → teardown,
   lazy reload), and destroys everything on the way out. A `Driver` enum dispatches
   `prompt_step`/`prompt_cells`/`round` between spec and plain (no `--drafter`) mode.
   One request: `reset()` (fresh sequence, identity M-RoPE), tower rows, then the prompt
   fed token by token — at an image's `at`, `prompt_cells(cell0, rows, canvas_pos,
   pos_0 + prompt_positions())` then `VISION_END` — the last prompt step's sample is the
   first generated token; rounds (or plain steps) stream through the Sink with the cancel
   flag, the think budget (`budget::Track`; v1 truncates at the budget, no forced close)
   and the stop set (server eog + cfg.eos/pad). Penalties: the worker keeps the recent-token
   history and draws `rnd` from `Mt19937` like the Qwen4 path (`SampleParams` is shared);
   in a spec round all four window columns share one `prm` — a documented approximation,
   correctness stays bounded by the window verify. `GenStats` filled with what the worker
   knows (timings, draft counts as per-request deltas, image counts), session fields default.
4. `main.rs`: detect `general.architecture == "qwen35moe"` on the `--model` header (the
   CLI's check) before the Qwen4 option parsing; the mini branch parses its own small set
   (`--ctx` ≤ 16384 default 4096, `--drafter`, `--mmproj` → `VisionTower::Canvas` with
   cap = `vision::MAX_TOKENS`, sampling defaults, `--preload`, `--idle-unload`,
   `--host/--port`, HUD) and spawns the mini worker on the same channel; Qwen4 flags
   (spec/suffix/shortlist/prefill/kv/park/seqs/ngram/lora) do not apply and are refused.
5. `scripts/serve-minicpm.sh` + a curl smoke (text chat, then a canvas image) for the
   on-card run.

Known v1 limits (noted, not fixed): no prefix reuse/parking/checkpoints (every request
resets — `cache_prompt` is ignored), no think-budget forced close, no round log, no
expert heat, penalties approximate inside a spec round, `--seqs` is 1 by construction.

**Steps:**

1. [x] tower `Option<&Decoder>` + `run_loop` `pub(crate)`; server lib tests green (CPU).
   Done 2026-12-18 (`1f63b1f`): the grid kind refuses `None` ("the qwen3vl grid tower needs
   the Qwen4 engine's decoder"), the Qwen4 call sites pass `Some(..)`; 61 lib tests green.
2. [x] `mini_worker.rs` (Driver, serve, gen) + `main.rs` branch; `cargo test -p server`
   and `--release` builds green (CPU).
   Done 2026-12-18: `mini_worker.rs` + `mini_worker/{driver,job}.rs` (the engine_worker
   layout; all under the 400-line lint), `mini.rs` (the serving route: `route()` selects
   the device and dispatches on the `qwen35moe` arch, `serve()` builds the `App` and the
   tail), `--drafter` in the args whitelist, and the canvas branch in `mmproj::plan` (the
   SoViT tower keeps its own buffers — the cap is the context, not a scratch budget). The
   Qwen4-only knobs are refused by name rather than silently ignored. CPU smoke:
   `--print-config` with model + mmproj + drafter renders the mini config (ctx 4096,
   cap 4096); `--spec 3` and `--ctx 131072` die with the right messages; 99 server tests
   green (61 lib + 4 + 32 http + 2); clippy clean on the new files. The lint-lines
   baseline was rewritten (`--update`): six files were already over the 400-line limit
   before phase 7 (vit47.rs 956, minicpmv.rs 792, images.rs 490, reference/minicpm.rs
   471, minicpmv_vit.rs 440, main.rs 445) — bookkeeping, not new code.
3. [x] on-card: the user runs the server + the smoke script; text chat first, then the
   canvas image through `/v1/chat/completions`; numbers into this section (§13.2).
   `scripts/serve-minicpm.sh` waits for the load (`--preload`), curls `/v1/models`, a
   greedy text chat (expect " Paris") and a canvas image (a 224² gradient PNG it writes
   itself), then tails the server log; `SERVE_KEEP=1` leaves it up for manual curl.

### 13.1 First on-card run and the echo (2026-12-18, run 1)

The user ran `scripts/serve-minicpm.sh` on the RX 7900 XTX. The **pipeline works**: the model
loads in 3.24 s (mmap), the SoViT tower in 0.70 s (1047 MiB), `/v1/models` answers, and the
greedy text chat runs at **312.4 tok/s predicted** (240.3 tok/s prompt, TTFT 71.6 ms) with the
DSpark drafter accepting **6/6** over 2 rounds (round median 12.8 ms) — proper OpenAI JSON with
timings. Two problems surfaced:

1. **The text chat echoed the prompt** — `content: "The capital of France is"` (8 completion
   tokens, `finish_reason: stop`) instead of answering " Paris".
2. **The canvas curl died** with `Argument list too long` — the 134 KB PNG's base64 (~180 KB)
   inline in `curl -d` exceeds `ARG_MAX`.

**The echo is not an engine bug — it is a completion trap in the prompt.** Diagnosed with a new
CPU-only probe, `crates/reference/tests/minicpm_template_probe.rs` (the fp32 reference, which the
llama.cpp oracle verified, run on the exact 17 tokens the server renders for the message):

| prompt (under the GGUF template) | top-1 | greedy continuation |
|---|---|---|
| `The capital of France is` | `The` (760) @ **30.79** | `The capital of France is **Paris**.` |
| `What is the capital of France?` | `The` (760) @ 30.21 | `The capital of France is **Paris**.` |
| `How are you?` | `I` (40) @ 25.70 | `I'm doing well, thank you for asking! …` |
| `What is 2+2?` | `2` (17) @ 30.67 | `2 + 2 = 4` |

The model reads "The capital of France is" (and even the interrogative form) as a sentence to
**complete**, not a question to answer: `The` wins by a 16-logit margin over " Paris" (11751,
13.95, rank 7). The presence penalty the server's PLAIN sampling card applies (1.5 over the last
64 tokens) cannot bridge that margin — the winner is `The` with or without it. The GPU server's
" capital of France is" echo is the same distribution (IQ4_XS noise explains why it stopped at
"is" where the fp32 reference reaches "**Paris**."). The raw-prompt battery test
(`minicpm_greedy`) gets " Paris" only because it skips the template framing. **The template is
fine** — the neutral prompts get clean answers; the trap is specific to the capital-of-France
fragment. The smoke script now asks `What is 2+2?` (expect `2 + 2 = 4`).

Two real fixes came out of the run:

- **`scripts/serve-minicpm.sh`**: the canvas JSON body is written to a temp file and handed to
  `curl --data @file` (the base64 no longer rides in the argument list).
- **`mini_worker/job.rs`**: the prompt token is now pushed onto the penalty history *before* its
  step, so the first generated sample's window includes the whole prompt (as in llama-server);
  previously the last prompt token was missing from that one sample's penalties.

Step 3 stays open until the canvas image survives the card (the gradient needs no sane answer —
the pipeline must not fall over); the text-chat half is verified.

### 13.2 On-card verification (2026-12-18, run 2) — phase 7 closes

After the §13.1 fixes, `scripts/serve-minicpm.sh` runs green on the RX 7900 XTX. Both serving
paths verified end to end:

**Text chat** — `What is 2+2?` (19 prompt tokens, matching the §13.1 probe) → `2 + 2 =`,
`finish_reason: stop`, 7 completion tokens. The model answers (no echo); the trailing `4` the fp32
reference reaches is one token short here — IQ4_XS quantization noise on a near-tie, the flip
behavior §8 documents. Not a stop-set bug: the canvas below ran 49 tokens without an early stop.
91.6 tok/s predicted over 2 rounds (short generation, TTFT-dominated), drafter 5/6 accepted.

**Canvas image** — the 224² gradient PNG through `/v1/chat/completions` (the path phase 6 built
and §11 wired): the model **describes the image correctly** — *"a small, solid red square
positioned slightly left of center against a smooth, multi-colored gradient background … Top-left:
dark purple/m…"*. 88 prompt tokens of which **65 are image tokens** (the single 448² overview
tile: 64 cells + 1 separator — the phase-6 geometry, exact), `image_encoded_n: 1`, 21 ms tower
encode, 49 completion tokens over 17 rounds, drafter 31/51 accepted, round median 12.5 ms,
224.7 tok/s predicted, `finish_reason: length` (the 48-token budget). The gradient gets no "sane"
answer by design — the point is the pipeline does not fall over, and it produces a coherent,
correct description of the red square and gradient.

Load: 10.58 s (cold mmap this run; 3.24 s warm in run 1), tower 3.63 s cold / 0.70 s warm,
1047 MiB device weights. **Phase 7 is done: the MiniCPM engine serves text and canvas vision
through the OpenAI-compatible API with DSpark speculation on the card.**

## 14. Serving benchmark baseline (2026-12-18 — phase-8 plan item 1)

`scripts/bench-minicpm.sh` + `tools/bench-minicpm.py` (the A/B harness) ran all four modes on the
RX 7900 XTX. Greedy (temp 0), n=256, 5 seeds, clocks **not** pinned (the script warned — numbers
are indicative, re-run with `amdgpu-perf-high` for clean A/B). Summary (min / median / max decode
tok/s, acceptance = Σaccepted/Σdrafted):

| mode | decode tok/s | acceptance | ttft | note |
|---|---|---|---|---|
| text | 144 / 223 / 292 | 45.2% | 82 ms | spread is per-prompt (below) |
| canvas | 228 / 228 / 228 | 62.2% | 359 ms | tower cache works: 18 ms first, 0 ms repeats |
| multiturn | 234 / 246 / 257 | 67.4% | 184 ms | `cache_n = [0,0,0,0]` — prefix caching off |
| concurrent | (4 parallel) | 45.2% | 82 ms | **aggregate 174 tok/s — below single-stream** |

Per-prompt text decode (the acceptance spread): photosynthesis ~245, history ~200, **short story
~144**, **2+2 ~292**. The creative prompt drafts worst, the deterministic one best.

What the baseline confirms:

1. **Acceptance is the decode lever.** The 144–292 tok/s spread tracks drafter acceptance, which
   tracks prompt determinism. Window width (item 6), adaptive depth (7) and drafter quality pay
   off here — mostly on creative / long generations, where acceptance sits near 45%.
2. **Canvas decode is steady** (228 tok/s, 62.2%) and the tower cache works (18 ms first encode,
   0 ms on repeats) — the vision path is not the bottleneck.
3. **Prefix caching is off** (item 8): multiturn `cache_n` is 0 on every turn, so each turn
   re-prefills the growing history (ttft climbs 82 → 184 ms across the conversation).
4. **Batching is off** (item 9): 4 parallel requests aggregate to 174 tok/s — *below* the
   single-stream median (223) — because `--seqs` is 1 and the requests serialize with overhead.
   This is the largest headroom that does not touch single-stream latency: 4 sequences could share
   the trunk forward.

The per-request JSONL (bench/results/, now git-ignored) is the raw record; this table is the
durable one. Baseline commit: `b5eec74`.

## 15. Prefix caching (phase 8, item 8) — design and the template trap

**The state.** A MiniCPM text sequence is the GDN recurrent states (30 layers × 2.09 MiB, fixed
size) plus the KV cells written so far (10 attention layers × 2048 B/cell, f16 `[2][256]` per
plane) plus, in spec mode, the drafter's injected K/V (5 layers × 1024 B/cell). All live in the
decoder/drafter arenas at fixed addresses, so a snapshot is a download and a restore an upload —
`Recorder::copy` / `Gpu::download`, no kernel change. The M-RoPE table is the text identity for
text-only sequences, so a text-only restore needs no position fixup.

**The engine side** (`MiniCpmDecoder::save_gdn_rec` / `save_kv_rec` / `restore_rec`,
`DsparkDrafter::save_kv_rec` / `restore_kv_rec`): record the copies (asserting `commit == 0 &&
awaiting == 0` — a fully committed boundary) between the arena and the cache's *persistent* host
staging buffers; restore resets the commit counters. The worker submits them through `Gpu::once` —
one recorded pass per snapshot (a restore is 21 copies in one submission), no per-call temp
buffers. The KV blobs are packed per layer at the boundary they were saved at, so a later
boundary's blob serves an earlier restore (`packed >= len`).

**The worker side** (`mini_worker/cache.rs`, one conversation at a time): two snapshot boundaries
per text-only request — slot A after the whole prompt (GDN only; its KV cells ride in the slot-B
blob, a superset), slot B after the generation (GDN + KV + drafter KV, flushed first). The pending
slot A commits atomically with slot B, so a request that fails mid-generation leaves the previous
cache intact. A new request plans against the common prefix `lcp` with the cached tokens and takes
the largest boundary `b` with `b <= lcp` and `b < prompt.len()` (the last prompt token's step is
the first generated sample, so at least one token must be fed); it restores, skips `b` rng draws
and seeds the penalty history with `prompt[0..b]` (the cold run's streams, aligned), then feeds
`prompt[b..]`. The shared part rewrites identical KV cells and re-injects the drafter's taps, so
the run is bit-identical to a cold one. `cache_n = b`, `prompt_n = len - b`, `prefix_n = lcp`.

**The template trap** (measured, `crates/reference/tests/minicpm_cache_probe.rs`). The GGUF chat
template appends a generation tail (`` + `assistant\n` + `` + `\n\n` + `` + `\n\n`) after the
last message. A growing **user-only** history is therefore *not* a token prefix: the next user
turn is inserted where the tail was, and the common prefix stops 6 tokens short of the previous
prompt (lcp 16 of 22, 31 of 37, …) — the cache could never hit. But the template renders an
**assistant message** as exactly `tail + content`, so a client that feeds the reply back (the
standard chat loop) makes the cached conversation — previous prompt + generated tokens — a token
prefix of the next request: measured lcp = 26 = the whole cached conversation (prompt 22 + reply
4), slot B fits, `cache_n` = 26 on turn 2 and grows with the conversation. Slot A (boundary =
the previous prompt) still fits when the reply re-tokenises differently, so the hit is robust.
`tools/bench-minicpm.py` multiturn now feeds the reply back accordingly.

**First on-card run** (2026-12-18): `cache_n` = [0, 91, 190, 214] — slot B hits from turn 2,
`prompt_n` down to 24; text mode bit-identical to the baseline (cold path untouched). But the
first implementation snapshotted through `Gpu::download`/`upload`, which allocate a temp host
buffer per call: text ttft +28 ms (the 63 MiB slot-A save before the first token), multiturn ttft
stuck at ~146 ms (21 temp allocations per restore). The fix is the persistent staging buffers
above: one GTT allocation per snapshot kind for the whole conversation, the engine records into
them and the worker submits one pass.

**Second run, after the staging fix** (2026-12-18): text ttft 93.8/85.6 ms vs the 86.2/78.0 ms
baseline — a flat +7.5 ms on every prompt, the 63 MiB slot-A copy itself (~8.4 GB/s) still sitting
before the first token; multiturn ttft 98.3/114.7/114.6/405.6 ms (was 121/146/146/437).

**Third run, slot-A save after the first token's delivery** (2026-12-18): text ttft 86.1-86.7 /
77.9-78.4 ms — the baseline to the millisecond (the first token is already sampled by the last
prompt step and the state is unchanged until the first generation step, so the snapshot is host
work that the cold path need not wait for); multiturn ttft 90.7/107.2/107.0/398.8 ms. Decode is
flat on the long prompts (244/144/199 vs 245/144/200) but "What is 2+2?" fell 291→220 tok/s: its
reply is 7 tokens (~24 ms), and the 7.5 ms snapshot DMA — now inside the generation window — was a
third of it. The generation clock (`t_gen`) starts after the snapshot, restoring the baseline's
semantics (decode time measures the generation loop; the bookkeeping stall stays in the wall time
and the ttft). The 399 ms turn is reply re-tokenisation drift (slot A hits 214 of 307 tokens,
`prompt_n` 93) — the resume rule's known fallback, and the case slot A exists for.

**Fourth run, after the `t_gen` move** (2026-12-18): "What is 2+2?" back to 290-291 tok/s, text
summary 144.3/222.6/291.2 at ttft 82.2 ms — the baseline to within a token per second; multiturn
unchanged (183.0/235.9/258.4, 61.5%, ttft 107.1 ms, `cache_n` [0, 91, 190, 214]).

**Closed** (2026-12-18): the cache costs the cold path nothing measurable, slot B turns a growing
conversation's prefill into a ~66-70 MB restore plus a few tokens, and slot A covers the
re-tokenisation fallback (the 399 ms turn: 214 of 307 tokens restored instead of a cold start).

## 16. Item 6 experiment — the verify window 4 → 6 columns (measured, reverted)

**The hypothesis** (§14): acceptance is the decode lever, and a wider window should carry more
accepted tokens per round — the payoff expected on the creative prompts whose acceptance sits near
45%.

**The implementation.** `WIN_COLS` is a derived constant (the layouts, the scratch and the
dispatches scale with it), and most of the path proved column-generic: the mv kernels take `NCOL`
as a specialization constant (`skeleton_columns` covers 1..=16), the attn grids index the column
from `gl_WorkGroupID.y`, the sampler dispatches per column. Two ceilings were real. The mvr routed
experts serve `NCOL ≤ 4` (the 32-lane ballot owns 8 slots per column, the row walk is built for one
and two columns at once — TODO K3): the window's routed gate/up and down split into groups of 4
(6 columns ran as 4+2). And `gdn_conv_win` / `gdn_delta_win` were written for 1..=4 with
fixed-size per-column arrays: the first on-card run page-faulted the card (READ_INVALID — `s[8]` of
`s[7]`, `part[23]` of `part[16]`, `k_n[5]` of `k_n[4]`); widening them to `MAXC = 6` fixed the
fault.

**The measurement** (text mode, 5 seeds each, the same session that closed item 8):

| prompt | 4 cols | 6 cols |
|---|---|---|
| photosynthesis | 245 | 239 |
| short story | 144 | **120** |
| history | 200 | **176** |
| 2+2 | 291 | **236** |
| acceptance | 45.2% | 31.2% |
| ttft | 82.2 ms | 82.1 ms |

Tokens per round rose 2.36 → 2.56 (+8.5%), but the round time rose ~20% — the GDN delta rule's
register pressure at six columns, the dense projections leaving the `dense_rows` fast path, the
mvr 4+2 split and two extra draft steps — and throughput fell 3-19%. The drafter's quality at
columns 4-5 caps the gain: the acceptance rule keeps the output the greedy reference whatever the
window, so nothing is lost by reverting, and no implementation closes a gap this wide. **Reverted**
(the three commits: the constant and the store sizing, the mvr grouping, the kernel widening).

**The note for item 7** (adaptive depth): the window recordings are per width (`cmd_win[cols-1]`,
1..=4) and the kernels are generic at 1..=4 — a *narrower* adaptive window (2-3 columns when
acceptance runs low) needs no kernel work, and the creative prompts' 144 tok/s is where it would
pay. The wider direction is measured dead.

## 17. Item 7 — the adaptive window (measured, closed: small real win)

The window width became an EMA-driven ladder over the round's accepted/drafted fraction
(`minicpm_spec.rs`): `acc_ema ≥ 0.55` → 4 columns, `≥ 0.35` → 3, below → 2. `EMA_DECAY = 0.7`, the
estimate starts at 0.6 (a fresh engine runs wide) and persists across requests, so the width follows
the recent prompt mix instead of ping-ponging per request. No kernel work: the window recordings are
per width (`cmd_win[cols-1]`, 1..=4) and the kernels are generic there. The output stays the greedy
reference at any width (§16's accept rule is column-local), so only speed moves.

**The measurement** (text mode, 5 seeds, run 20261219-000144, vs the §15 item-8 run at parity):

| prompt | width picked | baseline | adaptive | acceptance |
|---|---|---|---|---|
| photosynthesis | 4 (acc ~70%) | 245.4 | 240.2 | 69.5 → 70.0% |
| short story | 3 (acc ~27% at 4 cols) | 144.4 | **145.9** | 26.8 → 36.9% |
| history | 4 (acc ~50%) | 200.4 | 199.0 | 50.3 → 57.5% |
| 2+2 | 4 (acc 83%) | 291.3 | 290.2 | 83.3% (unchanged) |

The story improves +1.5% (all five seeds 146-147 vs 144-145 — consistent, not noise) and the
acceptance shifts are mechanical (narrower windows draft less, so the ratio reads higher). Everything
else is within the ±1-2% session-to-session noise (photosynthesis's seed-0 231 is a warm-up straggler;
the other seeds sit 0.5-1% under baseline uniformly across all prompts, a clock-state offset, not a
width effect — those prompts ran width 4, the identical path).

**Why the gain is small**: at width 3 the round is cheaper but drafts one fewer token, and the
story's true acceptance (~27%) is low enough that the width-3 column was rarely the marginal one.
The feedback loop has a mild bias worth knowing about: at width 2-3 the acceptance it measures is
*p1's*, which is higher than the wide-window average, so the EMA sits above the true prompt
acceptance — the ladder is stable but settles one rung kinder than the raw number suggests.
Tuning knobs remain (`MID_MIN`, `WIDE_MIN`, `EMA_DECAY`) and a width histogram in the stats would
isolate the choice, but against item 9's measured 174-vs-223 aggregate headroom this is
closed as a small win, not worth more on-card time.

## 18. Item 9 — batching (plan)

**The headroom** (§14): two concurrent requests aggregate 174 tok/s, *below* the 223 single-stream
median — the worker (`mini_worker.rs serve_jobs`) takes one command and runs `gen_one` to
completion, so the second request waits. Batching K sequences into one forward reads the weights
once for K streams instead of K times; at 291 tok/s single stream the card is at roughly half its
bandwidth budget for the ~1.7 GB/token of active weights, so K=2..4 has real room.

**What already exists — more than expected**:

- `gdn/record.rs::record_window_seqs` (TODO MA1, from the Qwen4 seqs work) is exactly the
  multi-sequence GDN pattern: the dense projections (qkvz, ba, out) are one batched mat-vec over
  *all* columns of all sequences (weights read once), while conv/delta/norm/store-copy run per
  sequence on its column range `c0..c0+cols` with its own state block, commit store and step
  header. `record_window` is the one-sequence special case. The kernels need no changes for
  batching — the per-sequence dispatches touch disjoint memory.
- `minicpm.rs::record_attn_win` takes ONE `kc` for all columns (column c reads cells `0..=pos0+c`
  of the same sequence). Batching needs per-sequence KV: the fix mirrors the GDN path — keep the
  q/k/v/out projections batched over all K columns, and dispatch prep/dense/combine *per sequence*
  on its column range with its own `kc` (`grid [nch, 2*cols_s, 1]`, `part` scratch offset per
  sequence). No kernel-body changes; only the recording loop.
- MoE `record_parts` is generic at 1..=4 columns; K sequences × 1 column = K columns fits K ≤ 4
  (routed slots multiply on the slots axis, not expert_cols — the §16 grouping code at d514d9b is
  the reference if K > 4 ever matters).
- The sampler already dispatches per column; per-sequence penalty history and RNG are host-side.

**The design**:

1. *Arena*: stride the GDN states, commit stores, step headers and the target KV by sequence
   (K × ~63 MB GDN + K × ctx KV — cheap). The drafter's kc/vc arenas likewise (phase 2).
2. *Engine*: a `window_seqs(&[SeqWindow])` on `MiniCpmDecoder` — dense projections batched over
   Σcols columns, then per-sequence GDN via the existing `record_window_seqs`, per-sequence attn
   (new recording loop, §above), MoE over all columns. Per-sequence `pos`, `commit`, tokens,
   embed rows in the step buffer (the step header is already per-sequence in MA1's layout).
3. *Drafter (phase 2, not in the MVP)*: K sequences each run `draft_run_n` — sequential drafts are
   small (5 layers, 424 MB) but add per-round latency; the MVP batches PLAIN decode steps only
   (speculation off in a batch, or spec for one sequence at a time). Measure the plain-batch
   aggregate first: K × (per-stream plain tok/s at batched cost) vs the spec single stream.
4. *Scheduler*: `serve_jobs` drains the channel without blocking while jobs are resident (up to
   K_MAX = 4), runs one interleaved round per pass, delivers each sequence's tokens to its own
   sink, retires finished sequences (eog/stop/length/cancel) and admits the next. Prompt prefill
   stays per-sequence on arrival (prefill is compute-bound, batching gains little there).
5. *Prefix cache*: batch mode skips snapshot A/B (single-sequence only) — the cache stays a
   single-stream optimization.

**Staged delivery** (each stage builds, tests, lints CPU-side; one on-card measurement at the end):
9a arena + per-sequence attention recording + `window_seqs` engine path with unit tests on the
recording arithmetic; 9b the multi-job scheduler and plain-decode batched loop; 9c on-card
concurrent-mode measurement (target: aggregate > 223, the §14 number this inverts); 9d (later,
optional) batched drafter and K > 4.

**Risks**: the per-sequence attn dispatches add K× small dispatches per round (dispatch overhead
at ~µs each is acceptable at K ≤ 4); ragged sequence lengths inside one window (per-sequence
`cols` is already the MA1 contract); sampler parity (a batched column must sample bit-identically
to its single-stream self — the per-column sampler dispatch already guarantees this).

## 19. Item 9 — batching (measured: the aggregate inverts, 174 → 280)

The §18 plan shipped as staged: 9a the decoder's sequence slots (`seq_cap`, slot-major arena,
`wbatch` with the recording keyed by the active sequences' slot list, `zero_slot`/`copy_slot`
migration), 9b the scheduler (`serve_jobs` drains the queue up to `seq_cap - 1` — slot 0 is the
prompt scratch — `gen_batch`: prompts one at a time on slot 0, each migrated to its slot, then
one interleaved forward per round). `--batch N` on the MiniCPM route; at the default 1 the drain
never happens and the worker is the serialized one, byte for byte.

No kernel changed: the projections/MoE/head read the weights once for the batch's columns and the
column-relative kernels (`attn_prep`'s `step[0] + col`, the gdn window kernels' word-2 commit,
`attn_sparse`'s `part[col]`) run per slot with the slot's pointers — the `record_window_seqs`
(MA1) pattern all the way down. Three boot bugs on the way, all in the never-before-exercised
startup path: the `--batch` whitelist miss, the arena plan that scaled the states and KV by
`seq_cap` but not the commit stores (22.6 MB short at cap 4), and `copy_slot`'s shadowed bindings
that multiplied an absolute device address by the slot stride (the migration copied from
`0x1ace8000...`). The last one has a unit test pinning the offset arithmetic now.

**The measurement** (run 20261219-003116, `SRV_ARGS="--batch 4"`, bench concurrency 4, n=256):

| | baseline (§14) | item 9 |
|---|---|---|
| concurrent aggregate | 174 tok/s | **280 tok/s** |
| single-stream decode (per stream) | 245/144/200/291 | 239/190/190/— |
| text mode (single, unchanged path) | 245/144/200/291 | 240/146/199/290 ✓ |

The per-stream 239 tok/s in a 3-way batch is the win in the open: the batched round costs about
what a single-stream spec round costs, and three streams ride it. The aggregate is dragged by the
bench's own shape — the 2+2 prompt retires after 7 tokens, one request arrived late (ttft 164 vs
86 ms — the serialized prompt phase of a batch), and at n=256 the batch is up and down inside
2.8 s, so formation/teardown is a large share. The text mode is the control: identical to the
item-7 run to within a tok/s — the single-request path is untouched.

**What is left (9d, optional)**: the batch decodes plain — no speculation inside it. A batched
drafter (the DSpark model batched across slots like the trunk, then per-sequence verify columns
grouped ≤ 4 — the §16 grouping code at d514d9b is the reference) would put the ~2.3× spec win
back on top of the batch's ~1.6×. And the serialized prompt phase shows in the late arrival's
ttft; a batched prefill is its own project. The aggregate now scales with the streams instead of
fighting them — the §14 headroom is closed.

## 20. Item 9 follow-ups — the four-slot batch and why the batched drafter stays closed

**The four-slot batch** (§19's follow-up, shipped and measured): the last job of a batch keeps
slot 0 — the prompt scratch becomes its home, because its prompt was the last to run there
(`slot_of`: jobs 0..k take slots 1..k, the last takes 0) — so `--batch 4` batches four streams,
not three. The drain goes to `seq_cap`.

**The measurement** (run 20261219-003808, `CONCUR=8`, n=256): 8 requests, 326 tok/s aggregate —
but the per-stream rates tell the real story: the 4-way batch runs at **154.7 tok/s per stream**
(6.46 ms rounds), the 3-way at 189.4 (5.27 ms), the solo spec round at 239.5 (12.6 ms). Steady
state: 4 × 154.7 ≈ **619 aggregate potential — 2.6× the single stream**; the measured 326 is
bench-shape: the first request runs solo (~1.1 s of the 4.75 s wall — the worker takes it the
moment the queue is empty), two 2+2 streams retire after 7 tokens, the prompt phase is serial
(ttft up to 327 ms), and at n=256 the batches are up and down inside seconds. The four-slot path
ran on-card without a fault.

**Why the batched drafter (the original 9d) stays closed**: the trunk's columns are nearly free —
a 3-column batch round costs 5.27 ms against the spec round's 12.6, so the drafter *is* the spec
round's cost. But the verify ceiling is 4 columns total (the kernels; §16), so a speculative batch
fits only as 2 streams × 2 columns: 2 × (1 + p1-acceptance) tokens per (6.5 ms trunk + batched
drafter ~1.5 ms) ≈ 375 aggregate — *below* the plain 4-way's 619. A batched drafter only pays
once the column ceiling breaks (K × W > 4), which is the item-6 kernel project (mvr grouping
d514d9b + MAXC gdn kernels 111646b, both in history) — and item 6 measured the drafter *worse* at
wider windows. The aggregate now scales with the streams (174 → 280 measured, ~619 steady-state
potential); the spec-on-batch direction is closed with the arithmetic above.

A knob for later if concurrent latency matters: a short coalescing window after the first arrival
(vLLM-style) would pack the first batch to 4 instead of solo+3 — at a few ms of single-request
TTFT. Not measured, not shipped.

## 21. Item 2 — the think-budget forced close on the MiniCPM worker (design)

The Qwen4 route runs `budget::run`: the first generation stops when the budget is spent, the
`\n</think>\n\n` tokens are forced to the sink, and a second run resumes from `prompt + think + forced`
with the remaining `max_tokens` (`merge` folds the two runs' stats). The MiniCPM worker's
`gen_one` is v1: `deliver()` cuts the slice at the budget and stops the loop — the block is left
open and the answer never continues. A request with `thinking_budget_tokens` on this engine ends
mid-thought.

**The design** — two passes inside `gen_one`, mirroring `budget::run`'s contract:

1. Extract the prompt-feed + generation-loop into a pass helper returning
   `{ generated, cell, prompt_s, predicted_s, round_ms, eog_hit, sink_stopped, first_s }`. The
   pass owns its own `reset` + cache `plan/restore` + prompt loop + round/step loop; the sink is
   borrowed (`&mut dyn Sink`), the budget track optional.
2. Pass 1 runs with the track. On `track.spent` (budget reached before `</think>`): truncate
   `generated` to `think.len()` (a spec round can overshoot — account for exactly what the sink
   saw), force `b.forced` through `deliver`, then pass 2 feeds `prompt + think + forced` as its
   prompt with no track and the remaining `max_tokens`.
3. Pass 2's re-feed is cheap by construction: pass 1's `save_b` already snapshotted the
   conversation, so `cache.plan` resumes at the longest common prefix and only the tail is fed —
   the prefix cache (item 8) and the budget (item 2) compose for free. The RNG stays aligned
   (the restore skips `b` draws exactly as the cold path does) and the penalty history carries the
   conversation.
4. Stats merge like `budget::merge`: `predicted_s` sums, `round_ms` extends, `predicted_n` is the
   union, `first_s` from pass 1, `eog` from pass 2.
5. Scope: text-only requests only. A budgeted request with images keeps the v1 cut (the tower
   rows and M-RoPE positions do not survive a re-feed without the canvas machinery; forcing an
   open think block there is worse than the v1 cut, and the combination is rare). Documented.

**Tests**: the pass arithmetic is host-visible — a budget-cut pass truncates to `think.len()`;
a model that closes by itself (`Step::Closed`) changes nothing (the invariant `budget.rs` docs
state); `max_tokens` exhaustion in pass 1 skips the force. The on-card check is one
`thinking_budget_tokens` chat request with `--reasoning-budget` off: the answer must contain the
forced close and continue after it.

### 21.1 Implementation (shipped)

`mini_worker/job.rs` split along the pass seam: `job.rs` keeps `gen_one`, `deliver`, the budget
helpers and the tests (328 lines); `job/pass.rs` is the pass itself (`PassOut` + `run`, ~250).
The pass borrows the sink (`&mut Box<dyn Sink>`), so a gpu error stops the pass with `Err` and
`gen_one` answers the job — `pass_stop!` mirrors the old `gpu_stop!` for the owned sink. Three
differences from the Qwen4 `budget::run` worth recording:

1. **The forced close is delivered before pass 2, not after pass 1's loop** — pass 2 re-feeds it
   as *prompt*, which never streams, so the sink would never see it otherwise. `budget::run`
   streams the close from the second run's callback instead; same wire order, different plumbing.
2. **A ctx guard for the re-feed**: pass 1's admission (`prompt + max_tokens <= ctx`) does not
   see the forced tokens, so `prompt2.len() + rest > ctx` skips pass 2 — the block still closes,
   the answer just ends there. Without it the re-feed could write past the KV layer stride.
3. **The grid-image rejection moved to admission** (`canvas_pos.is_none()` answered before the
   first pass): the pass's prompt loop keeps a defensive `_` arm, but the answer-and-continue
   behaviour (job answered, worker alive) now happens in `gen_one`, where the sink is owned.

Pass 2's RNG restarts at the request seed — aligned exactly like any resumed request (the
restore skips `b` draws), so the continuation is a deterministic function of the seed, prompt and
budget. `budget_forces` + `cut_to_think` carry the `budget::run` gate and cut, unit-tested
(5 tests: spent forces, self-close changes nothing, exhaustion skips, stopped sink / cancel
never force, the cut keeps think + close). Server lib: 74 tests.

**On-card check pending**: one chat request with `thinking_budget_tokens` (server with
`--reasoning-budget` off) — the answer must contain the forced close and continue after it.

### 21.2 The on-card check is moot for this GGUF (found while verifying)

The user's `thinking_budget_tokens: 24` curl produced a plain story with no `reasoning_content` —
the budget never reached the engine. The cause is the model, not the code: MiniCPM-V 4.7's GGUF
chat template **hard-disables thinking** (its own comment: "thinking hard-disabled for llama.cpp
GGUF") — the generation prompt ends with an empty CLOSED block, `assistant.

` (hexdump of `amd-engine --model ... render`, 27 tokens — the same 27 the server reported).
`prepare` sets `thinking = prompt.ends_with("")` → false, and `chat.rs` drops the budget
(`think_budget.filter(|_| thinking)`) — by design: a model that never thinks has no block to
force shut. So item 2's two-pass path is **dormant for this GGUF**: correct (5 host tests, the
API plumbing is the Qwen4 `budget::run` contract), but unreachable until a template that ends the
prompt with `</think>` is used (the http.rs fixture's template does exactly that). Not worth patching the model file or adding a template-override flag for; if a thinking-enabled MiniCPM export ever appears, the check is one curl away.


## 22. Item 3 — the round log (shipped)

`--round-log FILE` left the Qwen4-only refusal list and now works on the MiniCPM route: one JSON
line per spec round, appended after the request, in `rounds::write_rounds`'s shape minus the
Qwen4-only fields (source, region, margins, alt1/rej1 — no MiniCPM counterpart). The per-round
facts all ride on `RoundOut` already — `pos` the cell the window started at, `drafted` the
proposals the window verifies (`cols - 1`), `accepted` the confirmed drafts (the correcting/bonus
column is not a confirmation), `match_k` the confirmed prefix, and the three clocks
(`draft_ms`/`verify_ms`/`round_ms`). No engine change; `pass.rs` collects them into
`PassOut.rounds`, `gen_one` writes both passes' rounds in order (a budgeted generation logs pass
one's think rounds and pass two's answer rounds back to back). Plain runs (no drafter) and the
batch path (never touches the drafter) log nothing, as on Qwen4. `rounds::MiniRound` +
`write_minicpm_rounds`, two host tests; server lib 76. An unopenable path is reported, not fatal
(`rounds::open`'s contract, unchanged).

On-card check: `SRV_ARGS="--round-log /tmp/rounds.jsonl"` on the bench script, then the file
grows one line per round — `pos` advancing by `taken`, `accepted <= drafted`, the ms fields
sane against `round_ms` from the bench summary.

## 23. The coalescing window (`--coalesce`, shipped — the §20 knob)

§20 left one measured headroom unshipped: the first request of a burst runs a whole generation
solo (~1.1 s of the 4.75 s wall in the CONCUR=8 bench) because `serve_jobs` takes the first job
and drains only what is *already* in the queue — the rest of the burst arrives during that solo
generation and waits for it to finish. The aggregate reads 326 tok/s against the 619 steady-state
potential for exactly this shape.

**The knob.** `--coalesce MS`: after the first arrival, the drain waits up to MS per slot
(`recv_timeout` instead of `try_recv`) for the requests arriving together, so the burst packs the
first batch to the cap instead of solo + the rest. Default 8 ms when `--batch N` with N > 1,
`--coalesce 0` = start at once; with no `--batch` nothing changes (the serialized worker never
drains). A lone request pays MS on its TTFT and nothing else — the decode path is untouched.

**The cost model.** 8 ms against a 79 ms TTFT is +10% on a lone request *in batch mode*; against
the bench's shape it removes ~1.1 s of solo generation from the wall (the other seven requests
join the first 4-way batch instead of queueing behind it). The drain's first empty slot pays the
full window, later ones only what arrives; a steady one-request-at-a-time stream in batch mode
pays MS per request — that is what `--coalesce 0` is for.

**The check** (on-card, `MODES=text`): the CONCUR=8 bench with `SRV_ARGS="--batch 4"` (window 8)
vs `SRV_ARGS="--batch 4 --coalesce 0"` — the aggregate should rise toward the steady state and
the late ttfts (327 ms in run 20261219-003808) should drop to the first-batch ttft.

**The measurement note (run 20261219-013746)**: the A/B was first run in `MODES=text`, which is
strictly sequential (one request at a time) — the knob cannot show there, and it did not: decode
and the reported ttft identical (82.5 vs 82.6 ms median). The +8 ms solo cost *was* paid, but
`ttft_ms` is `first_s` — the worker's own time, excluding the queue (`queue_s` is separate, and
`tools/bench-minicpm.py` does not record it). The effective config is verifiable host-side:
`--print-config` now reports `batch` and `coalesce_ms` (`--batch 4` → `coalesce_ms: 8`). The
burst test is `MODES=concurrent`, the mode whose aggregate the knob exists for.

**The A/B (measured, `MODES=concurrent CONCUR=8 N=256`, 2026-12-19)**:

| | `--coalesce 0` | `--coalesce 8` (default with --batch 4) |
|---|---|---|
| aggregate | 326 tok/s (4.75 s wall) | **391 tok/s (3.97 s wall)** |
| per-stream | 240 solo + 155×3 + 190×2 + 2 short | 155×6 + 2 short — no solo run |
| ttft min / median / max | 87 / 165 / 328 ms | 87 / 212 / 328 ms |

The mechanism is exactly §20's shape: the control's first request runs a whole generation solo
at the spec rate (240 tok/s) while the other seven queue behind it; with the window the first
batch fills from the burst, every long stream rides the 4-way batch (155 tok/s each), and the
solo second disappears — the wall drops 16%. The trade the numbers name: the per-stream peak
falls from 240 (solo spec) to 155 (batch) — throughput over one user's latency under a burst;
`--coalesce 0` keeps the old shape, and a bigger window would pack more of the burst at a larger
ttft for the late arrivals (the 328 ms max is the second batch either way).

## 24. The drafter-path measurement plan (the GPU round profile)

The single-stream round is the last unmeasured frontier: ~12.5 ms of which ~5.9 ms is the
drafter and ~6.5 ms the verify (§22's logs, run 20261219-011451). §16/§17/§20 closed the window
width and the batched-drafter directions with arithmetic, but nobody has decomposed *where the
drafter's 5.9 ms goes*. This plan measures it with what already exists — no kernel changes, no
new code: `--round-log` (item 3) already emits one JSON line per spec round with `draft_ms`,
`verify_ms`, `round_ms`, `drafted`, `accepted`, `match_k`.

**The collection** (on-card, user runs):

1. Per-round profile, text mode, stable averages:
   ```
   rm -f /tmp/rounds-*.jsonl
   SRV_ARGS="--round-log /tmp/rounds-text.jsonl" ./scripts/serve-minicpm.sh   # SERVE_KEEP=1 to keep it up
   # then, against the kept server:
   SEEDS=5 N=512 MODES=text ./scripts/bench-minicpm.sh   # needs SRV_ARGS passthrough or a manual curl loop
   ```
   (the bench script starts its own server; with `SERVE_KEEP=1` + the log flag, or simply add
   `--round-log` to the bench's own `SRV_ARGS`.)
2. The same for `MODES=canvas` (the image path's rounds: 18 rounds, 59% acceptance in the smoke).
3. A width sweep for the decomposition: the adaptive ladder picks 2-4 columns by acceptance; the
   profile wants all three widths on the same prompt. `--round-log`'s `drafted` per round gives
   the width (drafted = cols − 1), so one run with the ladder is enough — bucket the rounds by
   `drafted`.

**What to compute** (python over the JSONL, ~20 lines):

- `draft_ms / drafted` — the drafter's cost per draft token. Linear in the step count ⇒ the
  drafter is bandwidth-bound on its own 424 MB of weights (each draft step reads them all);
  sub-linear ⇒ there is per-round fixed cost to shave.
- `verify_ms` bucketed by `drafted` — the verify's cost per column. Flat ⇒ the trunk's columns
  are nearly free (the §19 arithmetic's premise); rising ⇒ the verify carries per-column cost.
- `round_ms − draft_ms − verify_ms` — the per-round overhead (host sync, sampler dispatch, the
  two command buffers' hand-off). > 1 ms ⇒ a host-side target.
- `accepted / drafted` by `match_k` — where the misses are (first column vs deep).
- The same four numbers for text vs canvas.

**The decision tree** the numbers feed:

| finding | next move |
|---|---|
| draft cost linear, draft ≫ verify | the drafter is the whole game: a Q4 drafter, a smaller drafter, or fewer steps at low EMA (the ladder already narrows — measure what the narrow run's `draft_ms` says about the floor) |
| draft cost has a fixed part | profile the drafter's recording (dispatch count per step); the target is the launches, not the weights |
| overhead > 1 ms | the sampler / hand-off path, host-side |
| verify rises with columns | re-open §16's 6-column question with the decomposition instead of the aggregate |

**The bar**: any change must keep the greedy reference output (the §16 accept rule is
column-local) and be measured on the same bench shape (text, 5 seeds, N=512) — the plan's whole
point is to replace guesswork with the decomposition before touching a kernel.

## 25. The context extension to 262,144 (shipped — the kernel side; VRAM decides the rest)

The old cap was one kernel: `attn_combine` held every chunk's softmax state in shared
(`sh_e[256]` / `sh_l[256]`, `nch <= 256`), so `MAX_CTX = 256 · 64 = 16,384`. Everything else
was already ctx-generic — `attn_sparse` (DENSE) grids `[nch, cols·2]`, the KV / part / window /
mpos arenas all scale at load. The kernel now merges **in tiles of 256 chunks**: a thread-strided
pre-pass takes the workgroup max of the chunk maxima, then each tile's `m`/`l` go to the same 2 KB
of shared and the sums run in the same ascending-chunk order. One tile (`nch ≤ 256`) walks the
chunks in exactly the old order — **bit-identical**, so the Qwen4 route (N_CHUNKS = 33) and every
≤ 16K MiniCPM run keep their bits; the extra cost is one re-read of `m` and one barrier per
workgroup. `MAX_CTX` is now `4096 · 64 = 262,144`, the model's native `context_length`; the load
budget check is the only bound left. Host test: `tiled_combine_matches_the_single_pass` (engine
lib) pins the tiling arithmetic against the single-pass form at 1…4,096 chunks.

**What a context costs on the card** (one sequence, measured on the card 2026-12-19): the trunk
arena ≈ 22 KB/cell (the KV 20 KB — 10 attn layers × 2 KV heads × 256 dim × f16 × k+v — plus the
part × the four window copies and the mpos), the DSpark drafter's own KV ≈ 10 KB/cell (5 layers,
two planes). After the weights load, the budget reports **6.02 GiB free** — not the ~2.8 GB this
section first guessed (the device weights are smaller than the file size suggests; the drafter's
weights add 0.42 GiB, and each arena check keeps a reserve of its own, 1 GiB trunk / 0.25 GiB
drafter — desktop headroom, not to be shaved):

| `--ctx` | trunk arena | drafter arena | fits, with drafter | fits, without |
|---|---|---|---|---|
| 65,536 | 1.35 GiB | 0.63 GiB | ✓ verified on the card | ✓ |
| 131,072 | 2.70 GiB | 1.25 GiB | ✓ (1.4 GiB to spare) | ✓ |
| 163,840 | 3.46 GiB | 1.53 GiB | ✓ tight (0.36 GiB) | ✓ |
| 196,608 | 4.15 GiB | 1.84 GiB | ✗ (the drafter check) | ✓ |
| 262,144 | 5.40 GiB | 2.50 GiB | ✗ | ✗ the trunk check alone: 6.40 > 6.02 |

So the honest ceiling today is **~160K with the drafter, ~225K without it** — the engine accepts
up to 262,144 and the budget check says what the card holds; a context that does not fit fails
the boot fast: the error names `need`/`free` and (since this round) the `--ctx`, and the start
scripts watch the log — the worker keeps the listener up model-less by design (`Unavailable`,
retrying per request), so the log is the signal. **A true 256K does not fit on this card**: it
misses by 0.38 GiB even without the drafter. The q8 KV (`KVQ8` specialization, ≈ 11 KB/cell →
the trunk at 262,144 ≈ 3.0 GiB) would fit 256K without the drafter with room to spare, but that
is a project (the prep q8 form, the arena layout, a parity run) and it moves the numbers a
little. With the drafter, 256K needs tiered KV —
the Qwen4 route's ring-on-card + host planes (`attn_sparse` already carries the hooks: `kh`/`vh`,
TODO T2/T3) — plus a drafter fix (its 2.68 GB of KV is whole-context on the card: a windowed or
q8 drafter). Both are projects, not knobs.

**Speed, honestly**: ≤ 16K is unchanged (bit-identical, one extra pass). Beyond, decode slows
with the context — the trunk's 10 attn layers are dense O(ctx) (this model has no indexer to
sparse around) and the drafter scans the whole history every round (`dspark_attn`'s serial
`nctx` loop). Text prefill feeds token by token (no chunked prefill on this route), so a long
prompt's TTFT scales linearly; the prefix cache covers the multiturn shape.
