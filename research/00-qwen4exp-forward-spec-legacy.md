# Qwen4-35B-A3B (`qwen4exp`) — forward-pass specification

Derived from llama.cpp `origin/master` (contains `74e7f4465 model: qwen4 (#33626)`, `7dca4a8da` PLE conv,
`d35dc4d9e GDN: use replay instead of rollback (#31669)`) and from the GGUF headers of
`Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf` + `Qwen4-35B-A3B-mmproj-BF16.gguf`.
All `path:line` references are into `origin/master` of `/home/user/llama.cpp`
(read with `git show origin/master:<path>`). Nothing here was checked against the HF/PyTorch reference.
**Executed 2026-12-04 (Phase 3):** the Rust CPU reference (`crates/reference`) built from sections 3–9 matches
llama.cpp's CPU backend tensor by tensor (≤ 1e-6 relative per layer when llama.cpp's activation rounding is
emulated, KL ≤ 4e-13 on logits, identical expert ids, indexer block sets and MTP drafts); see section 16.

Status legend used below: **[V]** read directly in the cited code; **[H]** read from the GGUF header;
**[I]** inferred (derivation given); **[NV]** not verified.

## 0. Conventions

```
GGUF dims are ggml ne[] order: innermost (fastest-varying) first.
A 2-D weight printed as [a, b] is a matrix W with b rows and a columns:  y = W x,  x in R^a, y in R^b
    W[r][c] = flat[c + a*r]                     (row r is contiguous: a elements)
A 3-D expert weight [a, b, E]: E matrices of b rows x a cols:  flat[c + a*r + a*b*e]
Quantized tensors are quantized row-wise along ne[0]; ne[0] is always a multiple of the block size,
    so every matrix row starts on a block boundary (rows can be gathered/dequantized independently).
Activations: ggml tensor [d0, d1, d2] means index i0 + d0*i1 + d0*d1*i2.
Symbols:  D = n_embd = 2048        HC = 4 (streams)         DW = HC*D = 8192
          T = tokens in the ubatch  eps = 1e-6
          rms(x)   = x / sqrt(mean(x^2) + eps)          over ne[0]   (ggml/src/ggml-cpu/ops.cpp:4253-4273)
          sigmoid(x) = 1/(1+exp(-x));  silu(x) = x*sigmoid(x)
          softplus(x) = x > 20 ? x : log1p(exp(x))       (ggml/src/ggml-cpu/unary-ops.cpp:80-82)
```

All matmuls in the reference are plain `W x` with no bias anywhere in the text model (`build_lora_mm` with no
LoRA = `ggml_mul_mat`); there is not a single bias tensor in the two text shards except `blk.N.ssm_dt.bias`
(a 32-vector added to alpha, section 5). **[H]**

## 1. Hyperparameters

Generic keys are read in `src/llama-model.cpp:1608-1628` and `:1691-1756`; arch keys in
`src/models/qwen4exp.cpp:26-173`. Key name table: `src/llama-arch.cpp:233-429`.

| GGUF key (`qwen4exp.` prefix) | value **[H]** | llama.cpp field | use |
|---|---|---|---|
| `block_count` | 41 | `n_layer_all` | 40 trunk + 1 MTP block; `n_layer() = n_layer_all - n_layer_nextn = 40` (`src/llama-hparams.cpp:362`) |
| `nextn_predict_layers` | 1 | `n_layer_nextn` | block 40 is the MTP block (`qwen4exp.cpp:322-334`, asserted `== 1` at `:592`) |
| `context_length` | 1048576 | `n_ctx_train` | trained context; yarn orig ctx |
| `embedding_length` | 2048 | `n_embd` (D) | residual width per stream |
| `hyper_connection.count` | 4 | `dsv4_hc_mult` (HC) | number of residual streams; must be > 1 (`:45-52`); `n_embd_out = HC*D = 8192` (`:54`) is the width of the MTP hidden row |
| `hyper_connection.low_rank` | 256 | `hc_low_rank` (R) | bottleneck of every stream mixer |
| `attention.head_count` | 16 | `n_head` | full-attention query heads |
| `attention.head_count_kv` | 2 | `n_head_kv` | K/V heads (GQA, 8 query heads per KV head) |
| `attention.key_length` / `value_length` | 256 / 256 | `n_embd_head_k/v` | head dim; q total 4096, K and V 512 per token |
| `attention.layer_norm_rms_epsilon` | 1e-6 | `f_norm_rms_eps` | every RMS norm, the GDN l2 norm, the HC norms |
| `rope.dimension_count` | 64 | `n_rot` | only the first 64 dims of each 256-dim (or 128-dim indexer) head are rotated |
| `rope.dimension_sections` | [11,11,10,0] | `rope_sections` | interleaved M-RoPE section sizes (pairs) t/h/w/extra |
| `rope.freq_base` | 1e7 | `rope_freq_base_train` | theta base |
| `attention.recurrent_layers` | T,T,T,F × 10, then F | `is_recr_impl` | layer il is GDN iff `(il+1) % 4 != 0` for il < 40; il 3,7,…,39 and 40 are attention (`:151-159`) |
| `full_attention_interval` | 4 | – | only used if the bool array is absent |
| `ssm.conv_kernel` | 4 | `ssm_d_conv` | GDN causal conv kernel |
| `ssm.state_size` | 128 | `ssm_d_state` | GDN key head dim = value head dim (S) |
| `ssm.group_count` | 16 | `ssm_n_group` | GDN key heads (H_k) |
| `ssm.time_step_rank` | 32 | `ssm_dt_rank` | GDN value heads (H_v) |
| `ssm.inner_size` | 4096 | `ssm_d_inner` | H_v * S (value width) |
| `expert_count` | 256 | `n_expert` | MoE experts per layer |
| `expert_used_count` | 8 | `n_expert_used` | top-k |
| `expert_feed_forward_length` | 512 | `n_ff_exp` | expert hidden width |
| `expert_shared_feed_forward_length` | 512 | `n_ff_shexp` | shared-expert hidden width |
| `attention.indexer.head_count` | 4 | `indexer_n_head` | indexer query heads |
| `attention.indexer.key_length` | 128 | `indexer_head_size` | indexer key / query-head dim |
| `attention.indexer.top_k` | 2048 | `indexer_top_k` | token budget; 2048/4 = 512 blocks kept |
| `attention.compress_ratios` | 4 on il 3,7,…,39,40, else 0 | `dsv4_compress_ratios`, `indexer_kpool = 4` | block size of the pooled indexer keys; must be one value > 1 dividing top_k (`:62-79`) |
| `ple.layers` | [1] | `is_ple_impl` | PLE injected before layer 1 (0-based); exactly one layer supported, must be a GDN layer (`:89-104`, `:161-166`) |
| `ple.ngram_size` | 3 | `ple_ngram_size` | n-gram orders 2..3; conv dilation |
| `ple.heads_per_ngram` | 8 | `ple_heads_per_ngram` | `ple_n_heads = (3-1)*8 = 16` (`:116`) |
| `embedding_length_per_layer_input` | 128 | `ple_head_dim` | table row width; 16*128 = 2048 |
| `ple.conv_kernel` | 4 | `ple_conv_kernel` | PLE depthwise conv taps |
| `ple.eos_token_id` | 248044 | `ple_eos_token_id` | n-gram window reset token (`<\|endoftext\|>`) |
| `ple.image_token_id` | 248056 | `ple_image_token_id`, `ple_embd_token` | id hashed for embedding (image) positions (`<\|image_pad\|>`) (`:118-120`) |
| `ple.layer_multipliers` | [23703573157769, 20109073645365, 8052911324071] | u64[3] | hash multipliers m[0..2] |
| `ple.head_offsets` | 16 values, 0 … 150002747 | u32[16] | first table row of each head |
| `ple.head_vocab_sizes` | 16 primes, 10000019 … 10000339 | u32[16] | modulus of each head |
| `tokenizer.ggml.*` | see section 11 | | |
| `general.file_type` | 30 | | `LLAMA_FTYPE_MOSTLY_IQ4_XS` (`include/llama.h:149`); informational only, real types are per tensor |

Full arrays **[H]**:
```
head_offsets     = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
head_vocab_sizes = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
offset[15]+vocab[15] = 160003086 <= table rows 160003584 (converter pads; loader checks, qwen4exp.cpp:200-215)
```

Not in the file, so defaults apply **[V]**: `expert_weights_scale = 0` (no scaling, `src/llama-hparams.h:138`),
`expert_weights_norm_eps = 0` (clamp path), `swiglu_clamp_* = 0` (`src/llama-model.cpp:1688-1690`),
`f_attention_scale = 0` → `kq_scale = 1/sqrt(256)` (`qwen4exp.cpp:1072`), no SWA, rope scaling linear with factor 1,
`rope_type = LLAMA_ROPE_TYPE_IMROPE` (`src/llama-model.cpp:3980-3989`), `n_pos_per_embd = 4` (`src/llama-hparams.cpp:300-303`).

Derived sizes:
```
GDN:  key_dim = S*H_k = 2048;  value_dim = S*H_v = 4096;  conv_dim = 2*key_dim + value_dim = 8192   (qwen4exp.cpp:232-238)
      state per layer per seq  n_embd_s = S * ssm_d_inner = 128*4096 = 524288 f32  (= [128,128,32])    (llama-hparams.cpp:246-273)
      conv state per layer     n_embd_r = (4-1) * 8192 = 24576 f32                                    (llama-hparams.cpp:208-244)
PLE:  conv state = (4-1)*3*HC*D = 9 * 8192 = 73728 f32                                               (llama-hparams.cpp:283-290)
Attn: n_embd_k_gqa = n_embd_v_gqa = 512;  q+gate projection = 256*16*2 = 8192
```

## 2. Tensor inventory

912 tensors total: 911 in shard 1, `per_layer_token_embd.weight` alone in shard 2 (`split.tensors.count = 912`). **[H]**
Bytes computed from the header (elements / block_elems × block_bytes). "rows×cols" is the `y = W x` matrix shape.
Loader: `src/models/qwen4exp.cpp:175-335`; names: `src/llama-arch.cpp:691-699, 745-776, 799-807, 903-909`.

### 2.1 Global

| tensor | GGUF dims | matrix | type | bytes | role |
|---|---|---|---|---|---|
| `token_embd.weight` | [2048, 248320] | 248320 rows × 2048 | Q5_K | 349,634,560 | token embedding; row = 8 blocks = 1408 B |
| `per_layer_token_embd.weight` | [128, 160003584] | 160003584 rows × 128 | IQ4_NL | 11,520,258,048 | PLE hash table; row = 4 blocks = 72 B, row r at byte 72·r |
| `output_hc_norm.weight` | [8192] | [D, HC] | F32 | 32,768 | final mixer norm gamma |
| `output_hc_down.weight` | [8192, 256] | 256 × 8192 | Q8_0 | 2,228,224 | final mixer down |
| `output_hc_up.weight` | [256, 8192] | 8192 × 256 | Q8_0 | 2,228,224 | final mixer up |
| `output.weight` | [2048, 248320] | 248320 × 2048 | Q6_K | 417,177,600 | LM head (separate from `token_embd`; tying is only a fallback, `:194-197`) |

No `output_norm` exists: the final mixer is the output norm (`qwen4exp.cpp:188`, `:576-583`).
No `per_layer_token_embd.scale` tensor in this file (it only exists for FP8 tables, `:219-223`). **[H]**

### 2.2 Every block il = 0..40 (41×)

| tensor | GGUF dims | matrix | type il<40 / il=40 | bytes each il<40 / il=40 | role |
|---|---|---|---|---|---|
| `blk.N.hc_attn_norm.weight` | [8192] | [D, HC] | F32 | 32,768 | mixer-A norm gamma |
| `blk.N.hc_attn_down_inject.weight` | [8192, 260] | 260 × 8192 | Q8_0 / Q5_K | 2,263,040 / 1,464,320 | **fused**: rows 0..255 = `hc_attn_down`, rows 256..259 = `hc_attn_inject` |
| `blk.N.hc_attn_up.weight` | [256, 8192] | 8192 × 256 | Q6_K / Q5_K | 1,720,320 / 1,441,792 | mixer-A up; each row is exactly one 256-element block |
| `blk.N.hc_ffn_norm.weight` | [8192] | [D, HC] | F32 | 32,768 | mixer-B norm gamma |
| `blk.N.hc_ffn_down_inject.weight` | [8192, 260] | 260 × 8192 | Q8_0 / Q5_K | 2,263,040 / 1,464,320 | **fused**: rows 0..255 down, 256..259 inject |
| `blk.N.hc_ffn_up.weight` | [256, 8192] | 8192 × 256 | Q6_K / Q5_K | 1,720,320 / 1,441,792 | mixer-B up |
| `blk.N.ffn_gate_inp.weight` | [2048, 256] | 256 × 2048 | F32 | 2,097,152 | MoE router |
| `blk.N.ffn_gate_exps.weight` | [2048, 512, 256] | 256 × (512 × 2048) | IQ4_XS / Q5_K | 142,606,336 / 184,549,376 | expert gate proj; one expert = 557,056 B (IQ4_XS) |
| `blk.N.ffn_up_exps.weight` | [2048, 512, 256] | 256 × (512 × 2048) | IQ4_XS / Q5_K | 142,606,336 / 184,549,376 | expert up proj |
| `blk.N.ffn_down_exps.weight` | [512, 2048, 256] | 256 × (2048 × 512) | Q4_K / Q5_K | 150,994,944 / 184,549,376 | expert down proj; one expert = 589,824 B (Q4_K); row = 512 elems = 2 blocks |
| `blk.N.ffn_gate_inp_shexp.weight` | [2048] | 1 × 2048 | F32 | 8,192 | shared-expert scalar gate |
| `blk.N.ffn_gate_shexp.weight` | [2048, 512] | 512 × 2048 | Q8_0 / Q5_K | 1,114,112 / 720,896 | shared expert gate proj |
| `blk.N.ffn_up_shexp.weight` | [2048, 512] | 512 × 2048 | Q8_0 / Q5_K | 1,114,112 / 720,896 | shared expert up proj |
| `blk.N.ffn_down_shexp.weight` | [512, 2048] | 2048 × 512 | Q8_0 / Q5_K | 1,114,112 / 720,896 | shared expert down proj |

### 2.3 Recurrent (GDN) blocks: il in {0..39} with (il+1)%4 != 0 (30×)

| tensor | GGUF dims | matrix | type | bytes each | role |
|---|---|---|---|---|---|
| `blk.N.attn_qkv_gate.weight` | [2048, 12288] | 12288 × 2048 | Q5_K | 17,301,504 | **fused**: rows 0..2047 q, 2048..4095 k, 4096..8191 v, 8192..12287 z (output gate) |
| `blk.N.ssm_beta_alpha.weight` | [2048, 64] | 64 × 2048 | Q8_0 | 139,264 | **fused**: rows 0..31 beta, rows 32..63 alpha |
| `blk.N.ssm_conv1d.weight` | [4, 8192] | w[k, ch] = flat[k + 4·ch] | F32 | 131,072 | depthwise causal conv, 4 taps × 8192 channels (q, k, v order) |
| `blk.N.ssm_dt.bias` | [32] | | F32 | 128 | added to alpha |
| `blk.N.ssm_a` | [32] | | F32 | 128 | `-exp(A_log)` (negative), per value head |
| `blk.N.ssm_norm.weight` | [128] | | F32 | 512 | output RMS-norm gamma (per head dim, shared by heads) |
| `blk.N.ssm_out.weight` | [4096, 2048] | 2048 × 4096 | Q8_0 | 8,912,896 | output projection |

### 2.4 Full-attention blocks: il = 3,7,…,39 (10×) and the MTP block il = 40

| tensor | GGUF dims | matrix | type trunk / il=40 | bytes each trunk / il=40 | role |
|---|---|---|---|---|---|
| `blk.N.attn_q.weight` | [2048, 8192] | 8192 × 2048 | Q8_0 / Q5_K | 17,825,792 / 11,534,336 | **fused per head**: rows 512h..512h+255 = q of head h, rows 512h+256..512h+511 = gate of head h |
| `blk.N.attn_k.weight` | [2048, 512] | 512 × 2048 | Q8_0 / Q5_K | 1,114,112 / 720,896 | K (2 heads × 256) |
| `blk.N.attn_v.weight` | [2048, 512] | 512 × 2048 | Q8_0 / Q5_K | 1,114,112 / 720,896 | V (2 heads × 256) |
| `blk.N.attn_output.weight` | [4096, 2048] | 2048 × 4096 | Q8_0 / Q5_K | 8,912,896 / 5,767,168 | output projection |
| `blk.N.attn_q_norm.weight` | [256] | | F32 | 1,024 | q RMS gamma (shared by heads) |
| `blk.N.attn_k_norm.weight` | [256] | | F32 | 1,024 | k RMS gamma |
| `blk.N.indexer.q_proj.weight` | [2048, 512] | 512 × 2048 | BF16 | 2,097,152 | indexer queries, 4 heads × 128 |
| `blk.N.indexer.k_proj.weight` | [2048, 128] | 128 × 2048 | BF16 | 524,288 | indexer raw key |
| `blk.N.indexer.q_norm.weight` | [128] | | F32 | 512 | |
| `blk.N.indexer.k_norm.weight` | [128] | | F32 | 512 | |

### 2.5 PLE (il = 1 only) and MTP extras (il = 40 only)

| tensor | GGUF dims | matrix | type | bytes | role |
|---|---|---|---|---|---|
| `blk.1.ple_key.weight` | [2048, 8192] | 8192 × 2048 | BF16 | 33,554,432 | key projection (one 2048-vector per stream) |
| `blk.1.ple_value.weight` | [2048, 2048] | 2048 × 2048 | BF16 | 8,388,608 | value projection |
| `blk.1.ple_norm_key.weight` | [8192] | [D, HC] | F32 | 32,768 | |
| `blk.1.ple_norm_query.weight` | [8192] | [D, HC] | F32 | 32,768 | |
| `blk.1.ple_norm_conv.weight` | [8192] | [D, HC] | F32 | 32,768 | |
| `blk.1.ple_conv1d.weight` | [4, 8192] | w[k, ch] = flat[k + 4·ch] | F16 | 65,536 | depthwise conv, loaded as [4, 1, 8192] |
| `blk.40.nextn.eh_proj.weight` | [4096, 2048] | 2048 × 4096 | Q5_K | 5,767,168 | cols 0..2047 multiply the embedding, cols 2048..4095 the hidden stream |
| `blk.40.nextn.enorm.weight` | [2048] | | F32 | 8,192 | |
| `blk.40.nextn.hnorm.weight` | [8192] | [D, HC] | F32 | 32,768 | |
| `blk.40.nextn.hc_head_norm.weight` | [8192] | [D, HC] | F32 | 32,768 | MTP's own final mixer |
| `blk.40.nextn.hc_head_down.weight` | [8192, 256] | 256 × 8192 | Q5_K | 1,441,792 | |
| `blk.40.nextn.hc_head_up.weight` | [256, 8192] | 8192 × 256 | Q5_K | 1,441,792 | |

All `[8192]` gammas are loaded as `[D, HC]` (`TENSOR_ALLOW_RESHAPE`, `qwen4exp.cpp:190, 258, 262, 295-297, 330-331`):
`gamma[i, s] = flat[i + 2048*s]`, i.e. stream-major like the flattened residual.

Totals by type **[H]**: IQ4_XS 11.41 GB, IQ4_NL 11.52 GB, Q4_K 6.04 GB, Q5_K 1.46 GB, Q8_0 0.88 GB, Q6_K 0.55 GB,
F32 93 MB, BF16 71 MB, F16 64 KB; sum 32,025,533,952 B. Without the PLE table: 20.5 GB.

### 2.6 How the fused tensors were built (converter)

- Shared-input merges are `torch.cat([a, b], dim=0)` over output rows (`conversion/qwen.py:525-550`),
  declared in `conversion/qwen4exp.py:220-225`: `hc_*_down_inject = [down ; inject]`,
  `attn_qkv_gate = [qkv ; z]` and `ssm_beta_alpha = [beta ; alpha]` (GDN layers only).
  The loader accepts the split form too (`qwen4exp.cpp:241-255`); this file only has the fused form. **[H]**
- `in_proj_qkvz` is de-interleaved from per-head `[q,k,v,z]` to `[all q | all k | all v]` and `z` (`conversion/qwen.py:423-450`).
- GDN value heads are permuted from "grouped by key head" to **tiled** order (`conversion/qwen.py:505-516, 683-737`):
  in the GGUF, value head j pairs with key head `j % 16`. This permutation is applied consistently to the v rows of
  qkv, z, beta, alpha, `ssm_a`, `ssm_dt`, the v channels of `ssm_conv1d` and the columns of `ssm_out`, so an engine
  just uses the GGUF order with the `j % 16` rule.
- `ssm_a = -exp(A_log)`; `dt_bias → ssm_dt.bias`; conv weights squeezed (`conversion/qwen.py:471-477`).
- Every `*norm.weight` except `linear_attn.norm.weight` (= `ssm_norm`) is stored as `1 + w` (`conversion/qwen.py:478-479`,
  `conversion/qwen4exp.py:206-210`), so gammas are used as plain multipliers.
- `indexer.index_qk_proj` rows `[:512]` → `indexer.q_proj`, rows `[512:]` → `indexer.k_proj` (`conversion/qwen4exp.py:199-204`).
- `eh_proj = cat([fc_embedding, fc_hidden], dim=1)` (`conversion/qwen4exp.py:190-197`).
- HF name map: `gguf-py/gguf/tensor_mapping.py:3479-3540` (`attn_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}` etc.).

## 3. Token embedding and the PLE path

### 3.1 Embedding and the wide residual

```
e[t]      = dequant(token_embd.weight row tok[t])            # [2048], no scaling (tok_scale = 1, src/llama-graph.h:1335)
            (image/embedding positions: e[t] = the supplied 2048-vector)
res[t]    = [e[t], e[t], e[t], e[t]]                         # [D, HC]: HC identical copies   (qwen4exp.cpp:499-503)
```

### 3.2 PLE row indices (host side) — `qwen4exp.cpp:1283-1382`

```
inputs per position p of the sequence:
    c0 = tok[p]                    (embedding position: c0 = 248056)                         (:1317-1323)
    c1 = tok[p-1], c2 = tok[p-2]   read from the KV cells of the sequence (ext.tok, src/llama-kv-cache.cpp:1187-1207, 2159-2212);
                                   a cell written from an embedding stores 248056
    window reset (:1348-1356):  cut = false
        for s in 1..2:  t = cut ? NONE : tok[p-s]
                        cut = cut or t is missing (before sequence start) or t == 248044
                        c_s = cut ? 248044 : t
        # an EOS (or the start) makes that slot and every older slot read as 248044;
        # tok[p] itself being 248044 does not cut its own context
hash (u64 wrapping arithmetic, :1358-1369):
    mixed2 = (u64)c0*m[0] ^ (u64)c1*m[1]
    mixed3 = mixed2 ^ (u64)c2*m[2]
    for g in 0..7:   row[g]     = mixed2 % vocab[g]     + offset[g]          # bigram heads 0..7
                     row[8 + g] = mixed3 % vocab[8 + g] + offset[8 + g]      # trigram heads 8..15
```
A token shared by several sequences is rejected (assert at `:1338`). History needed for the hash: the 2 previous
token ids of the sequence (positions come from the cache, so a ubatch boundary is transparent).

### 3.3 PLE embedding and injection — `qwen4exp.cpp:1419-1440`, `:1442-1514`

Injected at the very top of layer 1 (before its `hc_attn` mixer), `qwen4exp.cpp:514-516`. `hidden = res` (layer-0 output).

```
emb[128*h + j] = dequant(per_layer_token_embd row row[h])[j]      h = 0..15, j = 0..127      # [2048]   (:1432-1436)
key   = ple_key   · emb                        # [8192] = [D, HC]
value = ple_value · emb                        # [2048]
key[:, s]   = rms(key[:, s])    * ple_norm_key[:, s]                 # RMS over the 2048 dims of one stream  (:1454-1459)
query[:, s] = rms(hidden[:, s]) * ple_norm_query[:, s]               # (:1460)
sc[s]   = (sum_i key[i,s]*query[i,s]) / sqrt(2048)                   # (:1463-1464)
gate[s] = sigmoid( sgn(sc[s]) * sqrt(max(|sc[s]|, 1e-6)) )           # sgn(0) = 0 → gate = 0.5   (:1466-1467)
gated[:, s]  = value * gate[s]                                       # [D, HC]  (:1471-1474)
nrm[:, s]    = rms(gated[:, s]) * ple_norm_conv[:, s]                # [D, HC] → flat x_t[8192]  (:1477-1480)
# depthwise causal conv over time, kernel K=4, dilation 3 (= ngram_size), per channel c of 8192   (:1482-1507)
y[c, t] = sum_{k=0..3} w[k, c] * x[c, t - (3-k)*3]                   # w[3] multiplies the current token; taps at t, t-3, t-6, t-9
          x[c, t'] for t' before the sequence start = 0 (zero-initialised state)
conv_out = silu(y)                                                   # [D, HC]
res = hidden + gated + conv_out                                      # (:1513)
```
State: the previous `(K-1)*dil = 9` vectors `nrm` (9 × 8192 f32 per sequence), stored as `[9, 8192]` time-major
(`cache_ple_r_l1`, `src/llama-memory-recurrent.cpp:139-147`; read/write `qwen4exp.cpp:1386-1417`, `src/llama-graph.cpp:4333-4358`).
The reference implements the conv as im2col + per-channel dot (`:1501-1507`); the formula above is what it computes **[I]**
(derivation: `x[k,t,c] = padded[t + 3k, c]`, current token at `padded[9 + t]`).

## 4. Hyper-connections (HC)

The residual is `res[D, HC]` per token (flat width 8192, stream-major: `flat[i + 2048*s]`). There are no layer norms;
each sub-block reads a mixed 2048-vector and writes its output back to all 4 streams with per-stream weights.

### 4.1 `hc_mix` (read) — `qwen4exp.cpp:360-428`

```
hc_mix(res, w_norm[D,HC], W_down_inject (260×8192), W_up (8192×256)):
    xn[:, s] = rms(res[:, s]) * w_norm[:, s]                 # RMS over the 2048 dims of each stream separately  (:375)
    li       = (W_down_inject · flat(xn)) / HC               # [260], scaled by 1/4 before the split             (:384-386)
    lo       = silu(li[0:256])                               # (:387, :393)
    inject   = li[256:260]                                   # [HC], NOT passed through silu                     (:388)
    g        = W_up · lo                                     # [8192] = [D, HC]                                   (:394)
    mixed[i] = (1/HC) * sum_s xn[i, s] * sigmoid(g[i, s])    # [D]                                                (:405-418; fused op ggml.h:2560-2565)
    return mixed, inject
```
### 4.2 `hc_combine` (write) — `qwen4exp.cpp:430-458`

```
hc_combine(res, out[D], inject[HC]):
    res[i, s] += out[i] * 2*sigmoid(inject[s])               # identity "comb": each stream adds the same block output
```
### 4.3 Layer skeleton — `qwen4exp.cpp:507-563`

```
for il in 0..39:
    if il == 1: res = ple(res)                                                        # section 3.3
    x, inj = hc_mix(res, hc_attn_norm, hc_attn_down_inject, hc_attn_up)
    a      = is_recr(il) ? gdn_layer(x) : attn_layer(x)                               # sections 5 / 6
    res    = hc_combine(res, a, inj)
    x, inj = hc_mix(res, hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up)
    f      = moe_ffn(x)                                                               # section 7
    res    = hc_combine(res, f, inj)
h_nextn = flat(res)                       # [8192]: the MTP hidden row, taken BEFORE the final mixer   (:565-568)
```
### 4.4 Output head — `qwen4exp.cpp:576-587`

```
xn       = rms(res[:, s]) * output_hc_norm[:, s]
lo       = silu( (output_hc_down · flat(xn)) / HC )          # [256]; no inject rows
g        = output_hc_up · lo                                 # [8192]
final[i] = (1/HC) * sum_s xn[i, s] * sigmoid(g[i, s])        # "result_norm" / the embedding output
logits   = output.weight · final                             # [248320]
```

## 5. Recurrent layer (gated delta net) — `qwen4exp.cpp:1095-1225`, `src/models/delta-net-base.cpp`, op `ggml/src/ggml-cpu/ops.cpp:11294-11496`

Input `x[2048]` = mixed stream of token t. S = 128, H_k = 16, H_v = 32.

```
# projections (one fused matmul each, :681-702, :1120-1128)
p    = attn_qkv_gate · x                       # [12288]
qkv  = p[0:8192]                               # conv input: q[0:2048] | k[2048:4096] | v[4096:8192]
z    = p[8192:12288]                           # [128, 32] output gate, head j at [128j, 128j+128)
ba   = ssm_beta_alpha · x                      # [64]
beta[j]  = sigmoid(ba[j])                      # j = 0..31                                   (:1139)
g[j]     = softplus(ba[32 + j] + ssm_dt.bias[j]) * ssm_a[j]      # <= 0, log-decay           (:1142-1146)

# causal depthwise conv over time, kernel 4 (:1160-1171; op ops.cpp:10081-10132)
c[ch]    = silu( sum_{k=0..3} ssm_conv1d[k, ch] * qkv_{t-3+k}[ch] )     # ch = 0..8191; k = 3 is the current token
           qkv_{t'} = 0 before the sequence start
conv state after the token = (qkv_{t-2}, qkv_{t-1}, qkv_t)   # the PRE-conv projections, [3, 8192] time-major

# split and normalise (:1178-1204; l2 norm src/models/models.h:14-18)
q[:, h] = c[128h : 128h+128]              h = 0..15
k[:, h] = c[2048 + 128h : ...]            h = 0..15
v[:, j] = c[4096 + 128j : ...]            j = 0..31
q[:, h] = q[:, h] / sqrt(sum(q[:, h]^2) + eps)        # rms_norm(x, eps/128) / sqrt(128)
k[:, h] = k[:, h] / sqrt(sum(k[:, h]^2) + eps)
                                                      # v is not normalised

# delta rule, per value head j with key head h = j % 16   (token loop inside ops.cpp:11294-11496)
S_j in R^{128×128}  (S[i][r]: i = key dim, r = value dim), fp32, zero at sequence start
    S_j      *= exp(g[j])                                        # scalar decay per head
    d[r]      = (v[r, j] - sum_i S_j[i][r] * k[i, h]) * beta[j]
    S_j[i][r] += k[i, h] * d[r]
    o[r, j]   = (sum_i S_j[i][r] * q[i, h]) / sqrt(128)          # read AFTER the update

# gated norm + output (:1212-1222, :714-724)
y[:, j] = rms(o[:, j]) * ssm_norm * sigmoid(z[:, j])             # RMS over the 128 dims of each head; sigmoid, not silu
out     = ssm_out · flat(y)                                      # [2048]; y head j at [128j, 128j+128)
```

State per sequence per GDN layer (all **fp32**: `type_r = type_s = GGML_TYPE_F32`, `src/llama-model.cpp:3501-3502`):

| state | shape | floats | notes |
|---|---|---|---|
| `S` (`cache_s_l<il>`) | [128, 128, 32] | 524,288 | memory order is transposed: `mem[i + 128*r + 16384*j] = S_j[i][r]` (comment "state is stored transposed" in the op) |
| conv window (`cache_r_l<il>`) | [3, 8192] | 24,576 | `mem[col + 3*ch]`, col 0 = oldest (`llama-graph.cpp:4350-4358`) |
| PLE conv window (layer 1 only) | [9, 8192] | 73,728 | section 3.3 |

Totals for 30 layers: S 15,728,640 f32 = 62.9 MB; conv 737,280 f32 = 2.9 MB. With replay enabled the conv row becomes
`[8192, 3 + n_pend]` channel-major plus pending k/v/g/beta rows (section 9.4).

## 6. Full-attention layer with the sparse indexer ("QSA") — `qwen4exp.cpp:1018-1093`, `:821-956`, `:959-1016`

Input `x[2048]`, token position `(pt, py, px, pe)`.

### 6.1 Projections, norms, gate

```
Qf   = attn_q · x                                   # [8192]
q[:, h]    = Qf[512h       : 512h + 256]            # h = 0..15                              (:1037-1039)
gate[:, h] = Qf[512h + 256 : 512h + 512]            #                                        (:1055-1059)
q[:, h] = rms(q[:, h]) * attn_q_norm                # RMS over 256                           (:1042)
k[:, j] = rms((attn_k · x)[256j : 256j+256]) * attn_k_norm      # j = 0..1                   (:1045-1052)
v[:, j] = (attn_v · x)[256j : 256j+256]             # no norm                                (:1048, :1062)
q = rope(q, pos);  k = rope(k, pos)                 # section 6.2                            (:1065-1066)
```
### 6.2 Interleaved M-RoPE — `src/llama-graph.cpp:1859-1880`, `ggml/src/ggml-cpu/ops.cpp:6351-6412, 6441-6593`, doc `ggml/include/ggml.h:1739-1766`

```
n_rot = 64 → 32 pairs; pair m rotates elements (m, m + 32) of the head vector (NEOX pairing); dims 64.. are copied.
theta_m = P_axis(m) * 1e7^(-m/32)                           # one geometric ladder over all 32 pairs, not per section
axis(m): m % 3 == 0 and m < 33 → t      (m = 0,3,…,30 : 11 pairs)
         m % 3 == 1 and m < 33 → h (y)  (m = 1,4,…,31 : 11 pairs)
         m % 3 == 2 and m < 30 → w (x)  (m = 2,5,…,29 : 10 pairs)
         otherwise → extra (never reached with [11,11,10,0])
x0' = x0*cos(theta) - x1*sin(theta);   x1' = x0*sin(theta) + x1*cos(theta)        (ops.cpp:6427-6437)
```
Position input is 4 int32 per token, section-major `pos[i + n*sec]` = (t, y, x, extra). Text tokens are expanded to
`(p, p, p, 0)` (`src/llama-graph.cpp:270-302`), so for text this is ordinary NeoX RoPE on the first 64 dims with base 1e7.
freq_scale = 1, no YaRN (`ext_factor = 0`, `mscale = 1`) with default context params (confirmed by parity up to 9000 tokens).
ggml computes the angles incrementally in f32: `theta_0 = p`, `theta_{m+1} = theta_m * base^(-2/64)` (`ggml_mrope_cache_init`);
the reference does the same, which gives 1e-7 agreement of `Qcur`/`Kcur`. The same call is used for the
256-dim attention heads and the 128-dim indexer heads (`qwen4exp.cpp:862, 876` call `build_rope`, not `build_rope_indexer`).

### 6.3 Indexer: block selection — `qwen4exp.cpp:821-956`, host side `src/llama-memory-hybrid-idx.cpp:388-480, 640-734, 750-1003`

Cells of a sequence are ranked by (position, cell); for a plain text sequence starting at position 0 the rank `r` of a
token equals its position. Block `b` = the 4 cells of ranks 4b..4b+3 ("by order", `qwen4exp.cpp:80-83`,
`llama-memory-hybrid-idx.cpp:447-451`). A block exists once all 4 members exist.

```
# per token, per attention layer
kraw = indexer.k_proj · x                                   # [128]  raw: no norm, no rope               (:838)
store kraw in the indexer cache row of the token (the "pooled" half of the row is written as zeros)     (:841-843)

# whenever a block b becomes complete (its 4th member is in this ubatch) or must be regrouped after an edit:
pooled_b = mean(kraw of ranks 4b..4b+3)                     # raw keys are read back FROM THE CACHE (cache dtype!)  (:849-858)
pooled_b = rms(pooled_b) * indexer.k_norm                   # (:859)
pooled_b = rope(pooled_b, position of the block's FIRST member: (t, y, x, t))   (:861-863; hybrid-idx.cpp:883-891)
store pooled_b in the "pooled" half of the cache row of the block's LAST member                          (:868)

# scoring for the query token of rank r
iq[:, a] = rope( rms((indexer.q_proj · x)[128a : 128a+128]) * indexer.q_norm, pos )      a = 0..3       (:873-876)
visible blocks: b < nv,  nv = min(#blocks of the sequence, floor((r+1)/4))               (hybrid-idx.cpp:952)
score[b] = (1/sqrt(128)) * sum_{a=0..3} relu(iq[:, a] · pooled_b)        for visible b, else -inf       (:881-882; op ops.cpp:12721-12790)
top      = the n_top = min(n_pool_padded, 2048/4 = 512) highest-scoring blocks (order irrelevant)        (:885-886; ops.cpp:8913-8950)
tail     = the (r+1) % 4 most recent cells: ranks r, r-1, …  (the incomplete block containing the token) (hybrid-idx.cpp:977-996)
attended = members of every picked block whose score > -inf   ∪   tail                                  (:892-955; ggml.h:2580-2597)
```
Consequences **[I]**:
- At most `512*4 + 3 = 2051` cells are attended (`n_sel`, `:804`).
- While the sequence has ≤ 512 complete blocks, every visible block is picked, so attended = all cells of rank ≤ r:
  the layer is exactly dense causal attention for contexts up to 2048(+3) tokens. The indexer only changes results beyond that,
  but its keys must be cached from token 0.
- When `(r+1) % 4 == 0` the token's own block is complete and visible and the tail is empty; the token then attends to
  itself only if its own block is among the top 512. This is how the code behaves (`indexer_kpool_select_tail`,
  `qwen4exp.cpp:80-83`); whether the HF reference does the same was not checked **[NV]**.
- The selection mask replaces the causal mask entirely (`:892-893`, `:1001-1005`).
- `n_pool_padded = max(64, pad64(#blocks + 1))` (`hybrid-idx.cpp:365-367`); padding blocks are masked with -inf and never live.
- Top-k ties are broken by `std::partial_sort` order on CPU (unspecified); backends differ.

### 6.4 Attention proper — `qwen4exp.cpp:959-1016`, `src/llama-graph.cpp:3197-3270`

```
store k[512] (post-norm, post-rope) and v[512] in the KV cache row of the token                (:989-995)
for query head h = 0..15, KV head j = h / 8  (GQA: integer division, ops.cpp:9021-9024, 9081-9085):
    s[c]   = (q[:, h] · K_c[:, j]) / sqrt(256)            for attended cells c (includes the token itself)
    p      = softmax(s)
    o[:, h] = sum_c p[c] * V_c[:, j]
o     = o * sigmoid(gate)                                  # elementwise, [256, 16] = 4096       (:1083-1086)
out   = attn_output · flat(o)                              # [2048]; head h at [256h, 256h+256)  (:1089)
```
### 6.5 What is cached per token

Default cache dtype is **F16** for K and V (`src/llama-context.cpp:4473-4474`); the indexer cache uses the same K dtype
(`src/llama-memory-hybrid-idx.cpp:68-71`). Flash attention reads K/V as F16 and accumulates in F32 (`llama-graph.cpp:3238-3262`).
**Measured:** on the CPU backend K/V are rounded to F16 inside flash attention even with `type_k = type_v = F32`
(only the F16-rounded reference reproduces `attn_pregate` to 1e-6).

| per token, per attention layer | elements | bytes @F16 |
|---|---|---|
| K (2 heads × 256, normed + rotated) | 512 | 1024 |
| V (2 heads × 256) | 512 | 1024 |
| indexer row: raw key [128] \| pooled key [128] (`indexer_kpool_row = 2`, `hybrid-idx.cpp:52-56`) | 256 | 512 |
| cell metadata (host): pos, y, x, token id (`src/llama-kv-cells.h:45-52`) | | |

Trunk: 10 layers × 2560 B = 25,600 B/token (3.36 GB at 131072 tokens). The MTP context adds one more layer (blk.40):
2,560 B/token. Because pooling reads the raw keys back from the F16 cache and scoring reads the F16 pooled keys,
block selection depends on F16 rounding **[I]** — relevant for bit parity beyond 2051 tokens.
The cache layers are `il < 40 && !is_recr(il)` for attention and indexer, GDN layers for the recurrent memory
(`src/llama-model.cpp:3444-3457`).

## 7. MoE FFN — `qwen4exp.cpp:1227-1281`, `src/llama-graph.cpp:2409-2826` (MoE), `:2191-2365` (shared expert)

Input `x[2048]` = mixed stream from the `hc_ffn` mixer.

```
logit  = ffn_gate_inp · x                                   # [256], F32 weights                      (llama-graph.cpp:2441)
prob   = softmax(logit) over all 256 experts                # LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX   (:2454-2457)
sel    = indices of the 8 largest prob (descending argsort, first 8; ggml.c:5467-5481)                (:2522)
w[n]   = prob[sel[n]] / max(sum_n prob[sel[n]], 6.103515625e-5)      # norm_w = true, clamp branch    (:2547-2566)
                                                            # no further scaling (expert_weights_scale = 0, :2569)
for n in 0..7, e = sel[n]:                                                                            (:2609-2760)
    gt = ffn_gate_exps[e] · x                               # [512]
    up = ffn_up_exps[e]   · x                               # [512]
    hn = silu(gt) * up                                      # ggml_swiglu_split(gate, up)             (:2677)
    y_n = ffn_down_exps[e] · hn                             # [2048]
moe    = sum_n w[n] * y_n                                   # weights applied after the down proj     (:2787-2815)

sh     = ffn_down_shexp · ( silu(ffn_gate_shexp · x) * (ffn_up_shexp · x) )                           (qwen4exp.cpp:1254-1262)
sg     = sigmoid( ffn_gate_inp_shexp · x )                  # one scalar per token                    (:1265-1268)
out    = moe + sh * sg                                                                                (:1271-1274)
```
Notes: gate and up are separate tensors in this file (the loader would also accept a merged `ffn_gate_up_exps`,
`src/llama-model.cpp:4193-4208`). No expert biases, no selection bias, no expert groups, no SwiGLU clamp
(`swiglu_clamp_exp[il] = 0`). `silu(gate)*up` for `ggml_swiglu_split` is inferred from the equivalent explicit branch
at `llama-graph.cpp:2662-2666`; confirmed by the parity tests (`ffn_moe_out` to 1e-7). Tie-breaking among equal probabilities
follows the backend's argsort **[NV]**.

## 8. Final mixer and logits

See section 4.4. There is no separate final norm tensor. `logits[248320] = output.weight · final[2048]`
(`qwen4exp.cpp:585-587`); llama.cpp returns raw logits (no temperature, no log-softmax). Only rows flagged for
output go through the head (`:570-574`).

## 9. MTP block (`blk.40`) and `draft-mtp`

### 9.1 Forward pass of the MTP graph — `qwen4exp.cpp:590-679`

One call processes tokens `x_p` at positions `p`, each paired with a hidden row `h[8192]`.

```
e     = rms(token_embd[x_p]) * nextn.enorm                              # [2048]                  (:645)
hn[:, s] = rms(h[:, s]) * nextn.hnorm[:, s]                             # h viewed as [D, HC]     (:642)
res[:, s] = nextn.eh_proj · concat(e, hn[:, s])                         # [2048] per stream, s = 0..3; e is the same for all streams  (:646-649)
x, inj = hc_mix(res, blk.40.hc_attn_norm, blk.40.hc_attn_down_inject, blk.40.hc_attn_up)
a      = attn_layer(x)            # section 6 with blk.40 weights, its OWN KV + indexer cache (MTP context), same positions/rope  (:654)
res    = hc_combine(res, a, inj)
x, inj = hc_mix(res, blk.40.hc_ffn_*)
res    = hc_combine(res, moe_ffn(x) with blk.40 experts, inj)                                     (:657-660)
h_out  = flat(res)                # [8192]: the h for the NEXT draft step                         (:662-667)
final  = mixer(res, nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up)   # as section 4.4 (:669-674)
logits = output.weight · final    # the shared LM head; token_embd is shared too                  (:676)
```
The MTP block has no PLE and no recurrent state. Its weights are loaded only when the model is opened with MTP enabled
(`nextn_flags`, `src/llama-model.cpp:4248-4262`; assert `qwen4exp.cpp:601-602`).

### 9.2 Contexts and memory

- Target context: full trunk; `llama_set_embeddings_nextn(ctx_tgt, true, masked=false)` makes every decode return
  `h_nextn[8192]` for **every** token of the batch (`common/speculative.cpp:2023`, `qwen4exp.cpp:565-574`,
  `src/llama-graph.h:1195-1202`).
- Draft context: `LLAMA_CONTEXT_TYPE_MTP` created on the same model, same `n_ctx`, `n_rs_seq = 0`
  (`common/speculative.cpp:3246-3285`). Its memory holds only layer 40: attention K/V + indexer, no recurrent layer
  (`src/llama-model.cpp:3459-3466`).

### 9.3 Driver — `common/speculative.cpp:1925-2455`, server `tools/server/server-context.cpp:3880-3960, 4734-4738, 4915-5013`

Definitions: target has decoded positions `< pos0`; `id_last` = the token just sampled for position `pos0` (not decoded yet);
`pending_h` = target `h_nextn` of position `pos0-1` (zeros before the first token, `:2036`).
MTP input at position p is `(x_p, h_{p-1})` and predicts `x_{p+1}`.

```
# (a) catch-up, after EVERY target decode of a batch B (prompt chunks and verify batches)   (process(), :2098-2243)
for k in 0..|B|-1:   feed MTP context (token B[k], pos B[k].pos, h = k == 0 ? pending_h : h_tgt[k-1]), no logits
    # fills the blk.40 K/V + indexer cache for those positions; image positions pass the embedding instead of an id
pending_h = h_tgt[|B|-1]

# (b) draft                                                                                  (draft(), :2245-2409)
tok, h, drafts = id_last, pending_h, []
for i in 0..n_max-1:
    logits, h_out = MTP(tok at pos0 + i, h)            # one single-token decode of the MTP context
    cand = top-10 of logits with probabilities from a top_k=10 sampler chain (:1997-2001; how p is normalised was not traced [NV])
    if cand[0].p < p_min: break                        # p_min default 0.0 → never
    drafts.push(cand[0].id)                            # greedy; with probabilistic=true the sampled id and the distribution are kept
    tok, h = cand[0].id, h_out                         # chained through the MTP block's own output residual   (:2381-2384)
if |drafts| < n_min: drafts = []

# (c) server: drop the draft cells from the MTP cache, then verify                           (server-context.cpp:3926-3936)
MTP.seq_rm(pos >= pos0)                                # ckpt.pos_max + 1 in the code; equals pos0 [I]
decode target batch [id_last, d_1..d_n] at pos0..pos0+n with logits on every row, then run (a) on that batch
for i in 0..n-1:  t = sample(target logits row i);  accepted.push(t);  if t != d_{i+1} or (t is EOG and i+1 < n): break
if all n matched: accepted.push(sample(row n))                                               (common/sampling.cpp:698-730)
n_acc = |accepted| - 1                                 # drafts confirmed; accepted.back() is the next id_last
pending_h = h_tgt[row n_acc]                           # accept(), speculative.cpp:2411-2431
target.seq_rm(pos >= pos0 + 1 + n_acc);  MTP.seq_rm(same)     # server-context.cpp:5013 (slot.mem wrapper not read [NV])
```
Defaults: `--spec-draft-n-max` 3, `n_min` 0, `p_min` 0.0 (`common/common.h:345-350`, `common/arg.cpp:4223-4296`);
the option also sets the target's `n_rs_seq = n_max` (`common/common.h:418-429`, `common/common.cpp:1750`).
Greedy drafting verifies by "sample from the target and compare"; the rejection-sampling variant
(`common/sampling.cpp:744-…`) is only used with `probabilistic = true`.

Single trained head: this model takes the "neither" mode (`chain_heads = false`, not memory-shared, `:1939-1945, 2020-2021`),
so one MTP block is applied autoregressively for all draft steps.

### 9.4 What rejection requires: GDN replay instead of rollback — commit `d35dc4d9e`, tag `[TAG_RECURRENT_REPLAY]`

Attention/indexer caches: `seq_rm` simply frees the cells of the rejected positions; the block layout is regrouped from
the edited position and affected pooled keys are re-pooled on the next decode
(`src/llama-memory-hybrid-idx.cpp:183-196, 417-435, 678-690`).

Recurrent state cannot be un-updated, so with `rs_replay` (`n_rs_seq > 0` on this arch, `src/llama-context.cpp:186-199`)
the memory keeps, per sequence and GDN layer (`src/llama-memory-recurrent.cpp:105-147`), with `n_pend = n_rs_seq + 1`:

| row | shape | content |
|---|---|---|
| `cache_s_l` | [128,128,32] | the **committed** state (before the pending tokens) |
| `cache_r_l` | [8192, 3 + n_pend] channel-major | conv window (3 columns) then the conv inputs (qkv) of the pending tokens |
| `cache_spk_l` / `spv_l` | [128,16,n_pend] / [128,32,n_pend] | post-conv, normalised k and v of the pending tokens |
| `cache_spgb_l` | [1,32,2·n_pend] | g of the pending tokens, then their beta |
| `cache_ple_r_l1` | [8192, 9 + n_pend] | same scheme for the PLE conv |

```
ubatch of n tokens for a sequence (delta-net-base.cpp:127-285, memory-recurrent.cpp:725-730, ops.cpp:11340-11436):
    n_rep = number of pending tokens that survived seq_rm since the last ubatch (0 if none)
    S     = committed state;  replay: for the n_rep kept pending tokens apply decay/delta update (no output)
    conv window = columns [n_rep, n_rep + 3) of the history row       (llama-graph.cpp:595-605)
    keep  = (2 <= n <= n_rs_seq + 1)
    if keep:  commit S (state after the replay); run the n new tokens on a scratch copy; store their k, v, g, beta
              and conv inputs as the new pending set (rs_pend = n)
    else:     run the n new tokens on S and commit the final state; conv row = last 3 columns; rs_pend = 0
seq_rm(pos >= p0) with rollback = last_pos - (p0 - 1):
    allowed iff 1 <= rollback <= rs_max (rs_max = n - 1 for a kept ubatch, else 0): rs_pend -= rollback   (memory-recurrent.cpp:236-258)
    otherwise it fails and the server restores a full state checkpoint instead               (server-context.cpp:4940-4971)
```
So the verify batch `[id_last, d_1..d_n]` (n ≤ n_max, i.e. ≤ n_rs_seq + 1 tokens) is always "kept": its outputs are
computed from the scratch state, nothing is committed, and the next decode replays exactly the accepted prefix.
A single-token decode (n = 1) is never kept; it replays whatever is pending and commits.

Engine-level requirement **[I]**: any mechanism with the same observable result is fine — e.g. snapshot the 30 states
(62.9 MB) + conv windows before the verify batch and re-run the accepted prefix, or reproduce the replay scheme above
(cost: per layer `n_pend × (2048 + 4096 + 64)` f32 of pending inputs). Replaying needs only the cached k/v/g/beta, not
the projections, so it is cheap (delta updates only).
Ubatch splitting keeps the last `n_rs_seq + 1` tokens of a sequence in one ubatch (`src/llama-memory-hybrid-idx.cpp:92-97`).

## 10. Prefill (batch) vs single-token decode

| aspect | prefill ubatch of T tokens | decode (T = 1) |
|---|---|---|
| matmuls (mixers, projections, MoE, head) | batched over T; identical per-token math | one vector |
| GDN | sequential over the T tokens inside one op, state carried token to token (`ops.cpp:11440`); conv reads the window `[3 prev, T new]` | one delta-rule step, one conv tap window |
| PLE hash | predecessors of token i come from the cache cells, which already include the ubatch itself (`llama-kv-cache.cpp:2159-2212`); chunked prefill = single-shot prefill | 2 previous token ids |
| PLE conv | window `[9 prev, T new]` | 9-vector history |
| indexer | all T raw keys are written first, then every block completed inside the ubatch is pooled, then each token is scored with its own visibility `floor((r+1)/4)` and tail (causal by construction) (`qwen4exp.cpp:838-887`) | pooling happens only when `(r+1) % 4 == 0`; otherwise 0 new blocks (the graph still pools ≥ 1 padded dummy, `hybrid-idx.cpp:729-733`) |
| attention mask | per-token selection mask `[n_kv, T]` replaces the causal mask | one mask row |
| logits | only rows with the output flag reach the head; with MTP active `h_nextn` is produced for all rows (`llama-graph.h:1195-1202`, `qwen4exp.cpp:535-543, 565-574`) | 1 row |
| output-row cropping | without MTP (or masked): after the last layer's attention, non-output rows are dropped before the last MoE (`:535-543`) | n/a |
| replay | a ubatch of 2..n_rs_seq+1 tokens is kept pending (9.4); longer ubatches commit | commits |
| graph sizes | `n_pool` padded to a multiple of 64, `n_top = min(n_pool, 512)` | same |

Numerics are otherwise identical: the reference has no decode-only shortcut. Sequences are independent
(`n_seqs` axis); a from-scratch single-sequence engine can ignore the stream/slot machinery.

## 11. Tokenizer

Header **[H]**: `tokenizer.ggml.model = gpt2` (byte-level BPE), `pre = qwen4`, 248,320 tokens, 247,587 merges
(each `"left right"` with exactly one space), `eos_token_id = 248046`, `padding_token_id = 248044`,
`add_bos_token = false`, `add_eos_token = false`, `clean_spaces = false`, no `bos_token_id` key.
Token types: 248,044 normal (type 1), 33 control (type 3, ids 248044..248076), 243 unused (type 5, `[PAD<id>]`, ids 248077..248319).

### 11.1 `qwen4` vs `qwen35` — `src/llama-vocab.cpp:2581-2589`

```
"qwen35": pre_type = QWEN35;                        clean_spaces = false
"qwen4" : pre_type = QWEN35;  ignore_merges = true; clean_spaces = false
```
The only difference is `ignore_merges`: a pre-tokenized word that is itself a vocabulary entry is emitted as that single
token without running the merges (`src/llama-vocab.cpp:739-742`). The converter picks `qwen4` when the HF
`tokenizer.json` has `model.ignore_merges` (tiktoken-style), otherwise the hash matches `qwen35`
(`conversion/qwen4exp.py:73-81`). `qwen2` uses a different regex (no `\p{M}`; `src/llama-vocab.cpp:395-403`).

### 11.2 Algorithm

```
1. Special-token partition (parse_special = true): the raw text is split at every occurrence of a special token's text;
   those become single tokens, the fragments in between go to BPE (tokenizer_st_partition, src/llama-vocab.cpp:3826-3832).
   With parse_special = false the special strings are tokenized as plain text.
2. Pre-tokenize each fragment with one regex (src/llama-vocab.cpp:410-416), leftmost alternative first:
     (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
     | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
     | \p{N}                                   # one digit per piece
     | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*           # (leading optional space)
     | \s*[\r\n]+
     | \s+(?!\S)
     | \s+
   llama.cpp has a hand-written matcher for exactly this string (unicode_regex_split_custom, src/unicode.cpp:764, 1378-1391).
3. Byte-encode each piece: every UTF-8 byte maps to one vocabulary character (GPT-2 table: space → 'Ġ', '\n' → 'Ċ', …;
   byte_encode = true, src/llama-vocab.cpp:623).
4. Per piece (src/llama-vocab.cpp:734-800):
     if the whole piece is a token → emit it (ignore_merges)
     else split into UTF-8 characters and repeatedly merge the adjacent pair with the lowest merge rank
          (rank = index in tokenizer.ggml.merges) until no pair is in the merge table
     any resulting symbol that is not in the vocabulary falls back to its single-byte tokens (:806-830)
5. No BOS/EOS is added (add_bos_token = false).
Detokenize: concatenate token texts, map the byte characters back to bytes; no space clean-up (clean_spaces = false).
```
### 11.3 Special tokens **[H]** (all type 3 = control)

```
248044 <|endoftext|>      248045 <|im_start|>      248046 <|im_end|>  (EOS)
248047 <|object_ref_start|>  248048 <|object_ref_end|>  248049 <|box_start|>  248050 <|box_end|>
248051 <|quad_start|>     248052 <|quad_end|>
248053 <|vision_start|>   248054 <|vision_end|>    248055 <|vision_pad|>  248056 <|image_pad|>  248057 <|video_pad|>
248058 <tool_call>        248059 </tool_call>
248060 <|fim_prefix|>     248061 <|fim_middle|>    248062 <|fim_suffix|>  248063 <|fim_pad|>
248064 <|repo_name|>      248065 <|file_sep|>
248066 <tool_response>    248067 </tool_response>
248068 <think>            248069 </think>
248070 <|audio_start|>    248071 <|audio_end|>     248072 <tts_pad>  248073 <tts_text_bos>  248074 <tts_text_eod>
248075 <tts_text_bos_single>  248076 <|audio_pad|>
248077..248319  [PAD248077] … [PAD248319]   (unused)
```
End-of-generation set in llama.cpp: the EOS id plus every token whose text is in a hard-coded list that includes
`<|im_end|>` and `<|endoftext|>` (`src/llama-vocab.cpp:3276-3307`), plus the FIM pad/repo/sep tokens if detected
(`:3260-3274`; which ids those resolve to for this vocab was not checked **[NV]**). An engine should stop on at least
248046 and 248044. Model-internal uses: 248044 is the PLE window-reset token, 248056 the PLE stand-in for image positions.

Engine checklist: byte-level BPE with ranks; the one regex (Unicode categories L, M, N and `\s`); `ignore_merges`
whole-word lookup; special-token splitting for template text; no BOS; `<think>`, `</think>`, `<tool_call>` … are single
tokens only when parsed as specials (always true for template-rendered prompts).

## 12. Chat template

The GGUF `tokenizer.chat_template` (11,373 bytes) is byte-identical to `models/templates/Qwen4-35B-A3B.jinja` at
origin/master **[V, compared]**. Line numbers below are in that file.

### 12.1 Rendering rules

```
inputs: messages, tools (optional), add_generation_prompt, enable_thinking ∈ {none,true,false} (default none),
        reasoning_effort ∈ {none,'xhigh','high','low','off'}, preserve_thinking (default true)        (:94-119)
effort (:102-114):
    enable_thinking none  → effort = reasoning_effort or 'high'
    enable_thinking true  → effort = reasoning_effort or 'high';  reasoning_effort == 'off' raises
    enable_thinking false → effort = 'off';  any other reasoning_effort raises

ALWAYS first (even if the conversation has its own system message, which is rendered additionally later)   (:120-125)
    <|im_start|>system\nReasoning effort is set to {effort}.[\n\n{tools block}]<|im_end|>\n
tools block (:55-71):
    # Tools\n\nYou may call one or more functions to assist with the user query.\n\n
    You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n
    {one JSON object per tool, each followed by \n; wrapped as {"type":"function","function":…} if needed}
    </tools>\n\nIf you choose to call a function, use exactly this format:\n
    <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>

per message (:184-213), role 'developer' is treated as 'system':
    system / user : <|im_start|>{role}\n{content}<|im_end|>\n
    assistant     : <|im_start|>assistant\n<think>{reasoning}</think>{content}{tool calls}<|im_end|>\n
                    reasoning = trim(reasoning_content or reasoning), '' if absent; the <think></think> pair is ALWAYS emitted
                    content   = trim(content);  no separator between </think> and content
                    with preserve_thinking = false, reasoning is blanked for assistant turns before the last user turn (:175-190)
    tool call     : <tool_call>\n<function={name}>\n  then per argument  <parameter={arg}>\n{value}\n</parameter>\n  then  </function>\n</tool_call>
                    value = the string itself, or tojson(value) for non-strings; arguments must be a dict (:72-93)
    tool          : <|im_start|>tool\n{content}\n<|im_end|>\n          (its own role; no <tool_response> wrapper)
content parts (:15-37): text → text; image/image_url → <|vision_start|><|image_pad|><|vision_end|>;
    video → <|vision_start|><|video_pad|><|vision_end|>;  audio → <|audio_start|><|audio_pad|><|audio_end|>
generation prompt (:214-220):
    <|im_start|>assistant\n<think>            and, if effort == 'off', immediately </think>
```
Tool-result ordering (:126-174): consecutive `tool` messages after an assistant turn are re-sorted into the order of that
turn's `tool_calls[].id` when every result is text-only and every `tool_call_id` matches; otherwise input order is kept.

`{% generation %}…{% endgeneration %}` (:200, :206) wraps the assistant body; it is a transformers marker for
`return_assistant_tokens_mask` and renders nothing. llama.cpp's Jinja engine ignores both tags
(`common/jinja/parser.cpp:219-220`). The header comment (:1-14) lists what the template deliberately does not do:
no anti-injection (message text containing special-token strings becomes control tokens when the rendered string is
tokenized with special parsing), arguments must be dicts, limited tool-result reordering.

Example (no tools, defaults, one user turn, `add_generation_prompt`):
```
<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>
```
### 12.2 Output parsing in llama.cpp — `common/parsers/qwen3-coder.cpp:3-200`

The Qwen4 template is handled by the Qwen3-Coder/Qwen3.5 PEG parser. It detects "compact" thinking by rendering with
`enable_thinking=false` and checking that the prompt ends in `<think></think>` (`:23-36`); then:

```
generated text = [reasoning] </think> [content] [<tool_call>…</tool_call>]* <|im_end|>
reasoning ends at "</think>" (an optional "\n" before it is dropped) or at "<tool_call>"            (:40-48, :85-88)
content ends at ("\n\n" | "\n" | "") + "<tool_call>" when tools are active                             (:192)
tool call  = <tool_call>\n<function=NAME>\n ( <parameter=ARG>\n VALUE \n</parameter>\n )* </function>\n</tool_call>
             VALUE: raw text up to "\n</parameter>\n" for string-typed parameters, otherwise JSON     (:108-160)
preserved (always-special) tokens: <tool_call>, </tool_call>, <think>, </think>                        (:16-19, :47)
```
How the server maps a request's `reasoning_effort` / `enable_thinking` into template variables was not read **[NV]**.

Server checklist: render the template (or hard-code the format above) → tokenize with special parsing → generate until
`<|im_end|>` / `<|endoftext|>` → split at `</think>` into `reasoning_content` / `content` (when the prompt ended with
`<think></think>` there is no reasoning) → parse `<tool_call>` blocks into `tool_calls` with a dict of arguments →
when replaying history, emit `<think>{reasoning}</think>` for every assistant turn.

## 13. Vision tower (mmproj)

Read from `~/llama.cpp-qwen4` (a4e5552db) and checked by the parity tests of TODO V3 (`crates/reference/tests/vit.rs`
against `tools/vision/refs.sh`): preprocessing bit-exact, every block within 2.6e-4 of llama.cpp when started from
llama.cpp's input, embeddings cosine ≥ 0.99994.

Header: arch `clip`, `projector_type = qwen3vl_merger`, 334 tensors (224 F32, 110 BF16), 902 MB.
`image_size 768`, `patch_size 16`, `embedding_length 1152`, `feed_forward_length 4304`, 27 blocks, 16 heads (72 dims),
`projection_dim 2048`, `spatial_merge_size 2`, mean = std = 0.5, `use_gelu`, LN eps 1e-6, all `is_deepstack_layers` false,
no `pre_ln`, no class embedding. The converter states the tower is an unmodified Qwen3-VL ViT (`conversion/qwen4exp.py:288-291`).

| tensor | dims | type |
|---|---|---|
| `v.patch_embd.weight`, `v.patch_embd.weight.1` | [16,16,3,1152] | F32 (the two temporal slices of the Conv3D; row c = [ch][ky][kx]) |
| `v.patch_embd.bias` | [1152] | F32 |
| `v.position_embd.weight` | [1152, 2304] | F32 (48×48 learned grid, row = 48 y + x) |
| `v.blk.N.ln1/ln2.{weight,bias}` | [1152] | F32 ×27 |
| `v.blk.N.attn_qkv.{weight,bias}` | [1152, 3456], [3456] | BF16 / F32 (rows: q 0..1152, k ..2304, v ..3456; head h = 72 h .. 72 h + 72) |
| `v.blk.N.attn_out.{weight,bias}` | [1152, 1152], [1152] | BF16 / F32 |
| `v.blk.N.ffn_up.{weight,bias}` | [1152, 4304], [4304] | BF16 / F32 |
| `v.blk.N.ffn_down.{weight,bias}` | [4304, 1152], [1152] | BF16 / F32 |
| `v.post_ln.{weight,bias}` | [1152] | F32 |
| `mm.0.{weight,bias}` | [4608, 4608], [4608] | BF16 / F32 |
| `mm.2.{weight,bias}` | [4608, 2048], [2048] | BF16 / F32 |

### 13.1 Preprocessing — `tools/mtmd/mtmd-model.cpp:656-683`, `mtmd-image.cpp:123-161, 210-500`

Input RGB8 (stb_image in llama.cpp, no EXIF). Limits: `min_tokens` 8, `max_tokens` 4096 (`--image-min-tokens`,
`--image-max-tokens`; the llama-swap route sets both to 1024), in pixels × 1024 (= 32²).
```
a = 32;  rhe = round half to even;  f32 arithmetic
W = max(a, rhe(w / a) · a);  H = max(a, rhe(h / a) · a)
if W·H > max_px:   beta = sqrt(h·w / max_px);  H = max(a, floor(h / beta / a) · a);  W likewise
elif W·H < min_px: beta = sqrt(min_px / (h·w)); H = ceil(h · beta / a) · a;          W likewise
```
Then a direct resize to W × H (the aspect ratio is not kept, no padding): Pillow's separable bicubic (a = −0.5,
support 2 · max(1, in / out), weights normalised and rounded to 22-bit fixed point, horizontal pass then vertical,
each clipped to u8). Then `v / 255`, `(v − 0.5) / 0.5`. `nx = W / 32`, `ny = H / 32` embeddings; `4 nx ny` patches.

### 13.2 Graph — `tools/mtmd/models/qwen3vl.cpp:3-186`, `mtmd-graph.cpp:82-102, 362-389, 558-628`

```
patch order (merge order): t → group b = t / 4, r = t % 4;  py = 2 (b / (pw/2)) + r / 2;  px = 2 (b % (pw/2)) + r % 2
x[t] = (W0 + W1) · patch(py, px) + bias                      # one frame fed to both temporal slices
x[t] += P(py, px)                                            # table as is at 48 × 48, else bilinear, aligned corners:
                                                             # src = i · 47 / (n − 1) per axis (f32), clamp, 4 taps
27 ×:
  h = LN(x; ln1)                                             # mean / variance over 1152, eps 1e-6, · w + b
  qkv = attn_qkv · h + b;   q, k, v = thirds;  per head 72 dims
  rope on q and k: pair j < 18:  (e[j], e[j + 36]) turned by  py · s^j;   pair 18 + j:  by  px · s^j;   s = 10000^(-1/18)
                   (GGML_ROPE_TYPE_VISION, sections 18 each, angles by repeated f32 multiplication)
  o = softmax(q · kᵀ / sqrt(72)) · v                         # all patches, no mask
  x += attn_out · o + b
  x += ffn_down · gelu_tanh(ffn_up · LN(x; ln2) + b) + b
x = LN(x; post_ln)
e[b] = mm.2 · gelu_tanh(mm.0 · concat(x[4b], x[4b+1], x[4b+2], x[4b+3]) + b) + b        # [2048], b row-major over nx × ny
```
ggml's CPU numerics on top of this (what the oracle dumps contain): the patch conv runs on an fp16 im2col with fp16
kernels; the input of every BF16 matmul is rounded to BF16; GELU goes through a table indexed by the fp16 input;
with flash attention (llama-server's default) K and V are fp16. The engine's own reference is plain f32
(`reference::vit`, `Act::F32`); its distance to llama.cpp is 0.8–1.9e-2 relative (cosine ≥ 0.9998), llama.cpp's
rounded graph reproduces to 5e-3–1.1e-2 free-running (rounding flips, see the test's comment).
HF's merger uses the erf GELU; llama.cpp uses tanh everywhere. llama.cpp is the reference here.

### 13.3 Insertion into the text sequence — `tools/mtmd/mtmd.cpp:1120-1124, 5104-5179`, `mtmd-helper.cpp:132-189`

mtmd wraps the embeddings with `<|vision_start|>` (248053) and `<|vision_end|>` (248054); no `<|image_pad|>` token is
decoded. The chat template renders an image part as `<|vision_start|><|image_pad|><|vision_end|>`, so the pad is the
place of the `nx · ny` embeddings. For image embedding i with the first cell at text position p:
`(t, y, x) = (p, p + i / nx, p + i % nx)`, extra = 0; afterwards `p += max(nx, ny)` (checked in the oracle's `pos.bin`:
12 embeddings of a 4 × 3 grid advance p by 4). The decode is causal, in cell order.
In the language model those cells (a) take the embedding as `e[t]`, copied to the 4 streams, (b) hash as token 248056
in PLE and store 248056 in the cell (section 3.2), (c) are ranked by (position, cell) for the indexer blocks, so
several cells share one temporal position (`src/llama-memory-hybrid-idx.cpp:369-374, 699-715`), (d) feed the embedding
to the MTP block.

### 13.4 Video — `tools/mtmd/mtmd.cpp:1669-1686, 1841-2175, 4725-4767`, `mtmd-helper.cpp:580-806`, `mtmd-image.cpp:862-905`, `mtmd-graph.cpp:362-389`

Read on 2026-12-09 from llama.cpp (a4e5552db) and from upstream: the release's `processing_qwen4.py` and
`video_preprocessor_config.json` (`Qwen/Qwen4-35B-A3B`, revision c93e56b8), and transformers 5.26.0
(`qwen3_vl/video_processing_qwen3_vl.py`, `qwen4_moe/modeling_qwen4_moe.py`). Sampling, timestamps, the sequence and
the positions are checked against the oracle of TODO AV3 (`tools/vision/refs-video.sh`, `refs/video/`); the HF side
was read, not run. llama.cpp is the reference; the two places where it differs from upstream are at the end.

**Release.** `pipeline_tag: image-text-to-text`, "Causal Language Model with Vision Encoder"; 1,466 tensors
(`model.language_model` 1,101, `model.visual` 333, `mtp` 31, `lm_head` 1), none for audio, no `audio_config`.
`config.json`: `image_token_id` 248056, `video_token_id` 248057, `vision_config.temporal_patch_size` 2.
`video_preprocessor_config.json`: `size.shortest_edge` 4096, `size.longest_edge` 25,165,824, `patch_size` 16,
`temporal_patch_size` 2, `merge_size` 2, mean = std = 0.5, `Qwen3VLVideoProcessor`; no fps or frame keys, so the
class defaults hold: `fps` 2, `min_frames` 4, `max_frames` 768, `do_sample_frames`. The card recommends
`longest_edge` 469,762,048 for long videos ("224k video tokens").

**Frame sampling** (source: N frames at f fps):
```
n   = min(max(int(N / f · 2), 4), 768, N)                    # 2 frames per second, 4 … 768, never more than there are
idx = rhe(i · (N − 1) / (n − 1)),  i = 0 … n − 1             # round(linspace(0, N − 1, n)), half to even; n = 1: idx = 0
```
Frames given without metadata (a list of pictures) have no f: HF then assumes f = 24 and takes them as sampled.

**Frame size** — one size for all frames of a video, F = 32, budget in pixels over all frames:
```
h, w: an edge below F first scales both by max(F / h, F / w), truncated to integers
T = ceil(n / 2) · 2;   H = rhe(h / F) · F;   W = rhe(w / F) · F
if   T·H·W > 25,165,824:  beta = sqrt(T·h·w / 25,165,824);  H = max(F, floor(h / beta / F) · F);  W likewise
elif T·H·W < 4,096:       beta = sqrt(4,096 / (T·h·w));     H = ceil(h · beta / F) · F;          W likewise
```
(HF; mtmd computes T as `nearbyint(n / 2) · 2` and beta from n instead of T — the same for even n, and for odd n
only at the edge of the budget.) So a video is at most 25,165,824 / 1,024 / 2 = **12,288 embeddings** at the
released budget, whatever its length; the image limits (`min_tokens`, `max_tokens`) do not apply to frames (the
oracle's 64 × 32 frames give 2 embeddings each pair). HF resizes with torchvision's antialiased bicubic on the
tensor; mtmd lets ffmpeg scale the stream (`scale=W:H:flags=bicubic+accurate_rnd+full_chroma_int:param0=0:
param1=0.5`) and then only rounds each frame to multiples of 32 with the image resize of 13.1
(`preprocess_video_frame`). Normalisation as for an image.

**Frame pairs.** Sampled frames 2k and 2k + 1 are one tower input: `x[t] = W0 · patch_2k(py, px) + W1 ·
patch_2k+1(py, px) + bias` (`v.patch_embd.weight` on the first frame, `.weight.1` on the second), then the graph of
13.2 unchanged — positions, RoPE and merger are those of one picture. An odd last frame is alone:
`(W0 + W1) · patch`, the still-image form (HF repeats the last frame, which is the same). `nx = W / 32`,
`ny = H / 32` embeddings per pair; ceil(n / 2) pairs.

**Sequence.** In place of the video, per pair k:
```
"<%.1f seconds>"  <|vision_start|>  nx · ny embeddings  <|vision_end|>
t_k = (idx[2k] / f + idx[min(2k + 1, n − 1)] / f) / 2                     # the midpoint of the pair's source times
```
The timestamp is plain text: `<` 27, one token per digit (`0` … `9` = 15 … 24), `.` 13, one digit, ` seconds` 6283,
`>` 29 — 6 to 8 tokens, so a pair costs `nx · ny` + 8 … 10 cells. `%.1f` of a binary float, half to even on exact
ties (0.25 → `0.2`); mtmd computes in f32 fps and double, HF in Python floats.
Oracle (`refs/video/*/media.txt`, `seq.txt`): 24 frames at 8 fps → n 6, idx 0 5 9 14 18 23, stamps 0.3 / 1.4 / 2.6;
20 frames at 8 fps → n 5, idx 0 5 10 14 19, stamps 0.3 / 1.5 / 2.4 (the last frame alone); 800 frames at 2 fps →
n 768, 384 pairs, stamps 0.2 … 399.2, 4,513 cells of which 768 are embeddings; 16 frames at 8 fps → n 4.

**Positions.** Every pair is placed as an image of 13.3: first cell at p, `(t, y, x) = (p, p + i / nx, p + i % nx)`,
then `p += max(nx, ny)`; the text between pairs advances p by one per token. Time is carried by the stamps and by
the order alone — t does not move inside a video beyond that (HF: `video_grid_thw` is split into one grid of t = 1
per pair, `get_rope_index`). Checked in `pos.bin` of all four clips (5 × 3: 10 → 15; 3 × 4: 34 → 38; 2 × 1: 10 → 12).

**Where llama.cpp and upstream differ** (both read in the code; only llama.cpp's side has been run):

| | llama.cpp (mtmd, the oracle) | upstream (`processing_qwen4.py`, `modeling_qwen4_moe.py`) |
|---|---|---|
| around the whole video | nothing: the pairs replace the media marker | the template's `<|vision_start|>` and `<|vision_end|>` stay, since only the `<|video_pad|>` id is replaced: `<|vision_start|><0.3 seconds><|vision_start|>…<|vision_end|>…<|vision_end|><|vision_end|>` (transformers' own `Qwen3VLProcessor` removes that wrapper; the vendored Qwen4 processor does not) |
| token of a video cell in the PLE hash (3.2) and in the cell | 248056 (`ple.image_token_id`, for every embedding cell) | 248057: `ple_input_ids` are the input ids, which hold `<|video_pad|>` at video cells |

The engine writes both the text around a video and the cell's token itself, so it can serve either form; the
oracle can only show llama.cpp's. What the oracle says about the first row: with the upstream wrapper written into
the prompt (`pairs3-outer`, `big4-outer`), the first token of the answer on the 2 × 96-embedding clip is `<think>`
(248068, as after every image prompt); without it, it is `<` (27, p 0.55) — the model goes on with a timestamp.
On the 3 × 15 clip both forms give `<think>`. Two clips, no generation: a hint that the wrapper belongs there, not
a result. The token question cannot be asked of llama.cpp at all.

**Distance of the oracle to itself.** Tower with and without flash attention: embeddings 0.5–0.9 % apart (as for
images), but the logits after the video then differ by a mean KL of 0.53 (2 × 96 embeddings) and 0.85 (3 × 15),
top-1 equal on 26 of 35 rows: after these small synthetic clips the model is unsure and every rounding shows.
An end-to-end KL gate on video needs its threshold from this pair of runs, and a tower gate on the embeddings.

## 14. Quantization formats present

Type ids: `ggml/include/ggml.h:219-249` (F32 0, F16 1, Q8_0 8, Q4_K 12, Q5_K 13, Q6_K 14, IQ4_NL 20, IQ4_XS 23, BF16 30).
Traits table: `ggml/src/ggml.c:672, 678, 746, 801, 809, 817, 881, 889, 903`. All multi-byte fields little-endian; structs are
packed with no padding (static_asserts next to each struct). `fp16` = IEEE 754 binary16. GGUF tensor data is aligned to
`general.alignment` (default 32, `ggml/include/gguf.h:47`, `ggml/src/gguf.cpp:616`); block structs inside a tensor are
byte-packed back to back.

| type | elems/block | bytes/block | bpw | struct (`ggml/src/ggml-common.h`) | dequant (`ggml/src/ggml-quants.c`) | size mod 4 |
|---|---|---|---|---|---|---|
| F32 | 1 | 4 | 32 | – | – | 0 |
| F16 | 1 | 2 | 16 | – | IEEE half → float | 2 |
| BF16 | 1 | 2 | 16 | – | `f32_bits = u16 << 16` | 2 |
| Q8_0 | 32 | 34 | 8.5 | `:251-255` | `:556-570` | 2 |
| Q4_K | 256 | 144 | 4.5 | `:326-337` | `:1539-1560` | 0 |
| Q5_K | 256 | 176 | 5.5 | `:344-355` | `:1741-1765` | 0 |
| Q6_K | 256 | 210 | 6.5625 | `:362-367` | `:1949-1976` | 2 |
| IQ4_NL | 32 | 18 | 4.5 | `:447-451` | `:2741-2757` | 2 |
| IQ4_XS | 256 | 136 | 4.25 | `:454-459` | `:2759-2779` | 0 |

```
Q8_0   { fp16 d @0;  i8 qs[32] @2 }
       w[i] = d * qs[i]

Q4_K   { fp16 d @0;  fp16 dmin @2;  u8 scales[12] @4;  u8 qs[128] @16 }          8 sub-blocks of 32
Q5_K   { fp16 d @0;  fp16 dmin @2;  u8 scales[12] @4;  u8 qh[32] @16;  u8 qs[128] @48 }
       get_scale_min_k4(j, q = scales):                                            (ggml-quants.c:889-896)
           j < 4:  sc = q[j] & 63;                         m = q[j+4] & 63
           else:   sc = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);   m = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
       for pair P = 0..3 (elements 64P .. 64P+63), bytes b = qs[32P .. 32P+31]:
           (sc1, m1) = scale_min(2P);  (sc2, m2) = scale_min(2P+1)
           Q4_K:  w[64P + l]      = d*sc1 * (b[l] & 0xF) - dmin*m1                 l = 0..31
                  w[64P + 32 + l] = d*sc2 * (b[l] >> 4)  - dmin*m2
           Q5_K:  w[64P + l]      = d*sc1 * ((b[l] & 0xF) + 16*bit(qh[l], 2P))   - dmin*m1
                  w[64P + 32 + l] = d*sc2 * ((b[l] >> 4)  + 16*bit(qh[l], 2P+1)) - dmin*m2
                  # qh[l] (l = 0..31) holds 8 high bits: bit 2P for the low-nibble half, bit 2P+1 for the high-nibble half of pair P

Q6_K   { u8 ql[128] @0;  u8 qh[64] @128;  i8 scales[16] @192;  fp16 d @208 }       16 sub-blocks of 16; d is LAST
       for half n = 0..1 (elements 128n ..), ql' = ql + 64n, qh' = qh + 32n, sc' = scales + 8n, l = 0..31, is = l/16:
           q1 = ((ql'[l]      & 0xF) | (((qh'[l] >> 0) & 3) << 4)) - 32   → w[128n +      l] = d * sc'[is + 0] * q1
           q2 = ((ql'[l + 32] & 0xF) | (((qh'[l] >> 2) & 3) << 4)) - 32   → w[128n + 32 + l] = d * sc'[is + 2] * q2
           q3 = ((ql'[l]      >> 4)  | (((qh'[l] >> 4) & 3) << 4)) - 32   → w[128n + 64 + l] = d * sc'[is + 4] * q3
           q4 = ((ql'[l + 32] >> 4)  | (((qh'[l] >> 6) & 3) << 4)) - 32   → w[128n + 96 + l] = d * sc'[is + 6] * q4

kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}   (ggml-common.h:1120-1122)

IQ4_NL { fp16 d @0;  u8 qs[16] @2 }
       w[j] = d * kv[qs[j] & 0xF];   w[16 + j] = d * kv[qs[j] >> 4]            j = 0..15

IQ4_XS { fp16 d @0;  u16 scales_h @2;  u8 scales_l[4] @4;  u8 qs[128] @8 }          8 sub-blocks of 32
       for ib = 0..7:  ls = ((scales_l[ib/2] >> 4*(ib%2)) & 0xF) | (((scales_h >> 2*ib) & 3) << 4);   dl = d * (ls - 32)
                       b = qs[16*ib .. 16*ib+15]
                       w[32ib + j] = dl * kv[b[j] & 0xF];   w[32ib + 16 + j] = dl * kv[b[j] >> 4]     j = 0..15
```
Row facts used elsewhere: every quantized tensor here has `ne[0]` ∈ {128, 256, 512, 2048, 4096, 8192}, a multiple of its
block size, so a row is a whole number of blocks (`ggml.c:1363` asserts this in `ggml_row_size`): token_embd row = 8 Q5_K
blocks (1408 B), PLE row = 4 IQ4_NL blocks (72 B), `hc_*_up` row = 1 block, `ffn_down_exps` row = 2 Q4_K blocks.

GPU-kernel implications: Q4_K / Q5_K / IQ4_XS blocks are multiples of 4 bytes and the tensor starts 32-aligned, so
u32 loads of whole blocks are aligned; Q8_0 (34 B), Q6_K (210 B), IQ4_NL (18 B), F16/BF16 are only 2-byte aligned —
use u16 loads, byte addressing, or repack at load time (a repack to a GPU-friendly layout changes no math).
Natural kernel unit: one output row = `n_in/256` super-blocks dotted with the input vector; for the three expert
tensors the 8 selected `512×2048` / `2048×512` slices are contiguous byte ranges (557,056 B / 589,824 B each).

Which tensors get which type is decided by the quantizer, not the loader; this file is a third-party dynamic ("UD")
mix, so only the header is authoritative. llama.cpp's own rules that are visible in the header: 1-D tensors stay F32;
`ssm_conv1d` and `indexer.{q,k}_proj` are never quantized (`src/llama-quant.cpp:354, 366-367`);
`per_layer_token_embd.weight` has a dedicated rule (`:107, 795-797`). Not studied further **[NV]**.

## 15. Per-token decode cost inventory (single sequence, T = 1)

Weight bytes are those a dequantising matvec must read; "MAC" = multiply-accumulates. This file's types assumed.

### 15.1 Trunk step

| step | weights read | bytes | matrix (rows × cols) | notes |
|---|---|---|---|---|
| token embedding | 1 row of `token_embd` (Q5_K) | 1,408 | gather 2048 | |
| PLE hash + gather (layer 1) | 16 rows of the IQ4_NL table | 1,152 | 16 × 128 | random access into 11.5 GB; llama.cpp reads it lazily on the host (`TENSOR_READ_LAZY`, `qwen4exp.cpp:217-218`; prefetch `:1372-1379`) |
| PLE key / value | BF16 | 33,554,432 + 8,388,608 | 8192 × 2048, 2048 × 2048 | once per token |
| PLE norms + conv | F32 ×3, F16 | 98,304 + 65,536 | 4 taps × 8192 | reads 9 × 8192 f32 history |
| **per layer ×40:** hc_attn mixer | norm F32, down_inject Q8_0, up Q6_K | 32,768 + 2,263,040 + 1,720,320 | 260 × 8192, 8192 × 256 | 2.13 M + 2.10 M MAC |
| hc_ffn mixer | same types | 4,016,128 | same | |
| **GDN layer ×30:** qkv+gate | Q5_K | 17,301,504 | 12288 × 2048 | 25.2 M MAC |
| beta/alpha | Q8_0 | 139,264 | 64 × 2048 | |
| conv | F32 | 131,072 | 4 × 8192 | + 3 × 8192 f32 state |
| delta rule | – | – | 32 heads × 128 × 128 | reads+writes 524,288 f32 (2.1 MB) state; ≈ 3 × 0.52 M MAC |
| ssm_out | Q8_0 | 8,912,896 | 2048 × 4096 | 8.4 M MAC |
| **attention layer ×10:** q+gate | Q8_0 | 17,825,792 | 8192 × 2048 | 16.8 M MAC |
| k, v | Q8_0 | 2 × 1,114,112 | 512 × 2048 each | |
| indexer q, k | BF16 | 2,097,152 + 524,288 | 512 × 2048, 128 × 2048 | |
| indexer scoring | cache: pooled keys | n_blocks × 128 × 2 B | 4 heads × 128 × n_blocks | 8.4 MB / 16.8 M MAC at 32,768 blocks (131k ctx); + top-512 select |
| attention | cache: K, V of ≤ 2051 cells | ≤ 2051 × 2048 B = 4.2 MB | 16 heads × 256 × n_sel | ≤ 8.4 M MAC for QK, same for V |
| attn_output | Q8_0 | 8,912,896 | 2048 × 4096 | |
| **MoE ×40:** router | F32 | 2,097,152 | 256 × 2048 | softmax + top-8 |
| 8 experts gate + up | IQ4_XS | 8 × 2 × 557,056 | 8 × 2 × (512 × 2048) | 16.8 M MAC |
| 8 experts down | Q4_K | 8 × 589,824 | 8 × (2048 × 512) | 8.4 M MAC |
| shared expert | Q8_0 ×3, F32 gate | 3 × 1,114,112 + 8,192 | 512 × 2048 ×2, 2048 × 512 | |
| final mixer | F32, Q8_0 ×2 | 32,768 + 2 × 2,228,224 | 256 × 8192, 8192 × 256 | |
| LM head | Q6_K | 417,177,600 | 248320 × 2048 | 508.6 M MAC — the largest single read |

Sums (bytes of weights touched per generated token):

```
HC mixers        40 × 8,032,256   = 321.3 MB
GDN layers       30 × 26,485,504  = 794.6 MB
attention layers 10 × 31,591,424  = 315.9 MB   (+ cache reads, context dependent)
MoE              40 × 19,079,168  = 763.2 MB   (13.6 MB of it are the 8 routed experts)
PLE (layer 1)                       42.1 MB
final mixer + LM head              421.7 MB
total                            ≈ 2.66 GB per token
```
Observations for kernel fusion **[I]**: (1) each mixer is `rms → 260×8192 matvec → silu → 8192×256 matvec → sigmoid-weighted
mean`, a natural single kernel, and its `inject` output feeds the following `hc_combine` AXPY over 4 streams;
(2) the GDN layer has exactly two input matvecs sharing one input (12288 and 64 rows) and one output matvec;
(3) router softmax/top-8 must finish before the expert slices are known (data-dependent addressing);
(4) the LM head is 16 % of all weight traffic — for drafting, llama.cpp still computes the full logits.

### 15.2 MTP draft step (blk.40 types)

```
eh_proj (4 streams × 2048×4096, Q5_K)                         5,767,168
2 mixers  2 × (32,768 + 1,464,320 + 1,441,792)                5,877,760
attention q 11,534,336 + k,v 2 × 720,896 + out 5,767,168 + indexer 2,621,440   = 21,364,736
MoE router 2,097,152 + 8 × 3 × 720,896 + shared 3 × 720,896 + 8,192           = 21,569,536
MTP final mixer 32,768 + 2 × 1,441,792                        2,916,352
LM head (shared)                                            417,177,600
total ≈ 474.7 MB per draft token, 88 % of it the LM head
```
plus one MTP catch-up pass (same cost minus the two final lines) for every token the target decodes.

### 15.3 Per-sequence state

```
GDN states           30 × 524,288 f32          62.9 MB
GDN conv windows     30 × 24,576 f32            2.9 MB      (replay mode: 30 × 8192 × (3 + n_pend))
PLE conv window      73,728 f32                 0.3 MB
pending inputs       30 × n_pend × 6,208 f32    (replay mode only; 3.0 MB at n_pend = 4)
KV + indexer cache   25,600 B / token (F16)     3.36 GB at 131,072 tokens; MTP context + 2,560 B / token
cell metadata        pos, y, x, token id per cell (host)
```

## 16. Open questions, unverified items, parity test plan

### 16.1 Not verified / open

Resolved by the Phase 3 parity tests (2026-12-04) and removed from this list: SwiGLU form `silu(gate)*up`; GDN output
gate `sigmoid(z)` and l2-norm form; MoE weights (softmax → top-8 → renormalise); interleaved M-RoPE = NeoX RoPE for text,
no YaRN; final mixer / LM head; PLE path incl. EOS window reset and dilated conv; indexer pooling (from F16-rounded
cached raw keys), scoring, visibility `floor((r+1)/4)`, tail and top-512 block selection (identical sets for all tokens
of a 2600-token prompt); MTP block and greedy draft chaining; ground-truth question (decision: f32-activation
oracle, TODO-history.md 3.1); tokenizer (Phase 2.5); llama-debug options. Graph-name notes for comparisons: `hc_gate` is the
pre-sigmoid up projection, the GDN `norm-N` is the plain RMS before the gamma, `Kcur#0`/`Vcur#0` are the raw
projections and `Kcur#1` the roped K.

Still open:

1. No comparison against the HF implementation (`transformers` Qwen4Exp classes are only referenced in comments,
   e.g. `qwen4exp.cpp:47-48`); llama.cpp is the only reference.
2. Indexer intent for a token that completes a block (may not attend to itself beyond 512 blocks): the code behaviour
   is reproduced exactly; whether HF does the same is unknown (section 6.3).
3. Top-k / argsort tie-breaking (indexer top-512, MoE top-8) is backend dependent; no exact ties were observed.
4. F16 rounding of cached K/V/indexer keys changes block selection past 2051 tokens slightly; an engine with another
   cache format must pass the KL gate.
5. llama.cpp's CPU backend rounds every matmul input to Q8_0/Q8_K/BF16 (`vec_dot_type`, `ggml-cpu.c:222-339`). That is
   worth 1–7 % per layer and makes llama.cpp's greedy output differ from itself between batched and incremental
   decoding (5–10 of 256 steps). Whether the Vulkan baseline (q8_1 integer-dot paths) has similar noise was not measured.
6. Optional "Hadamard rotation" of K/V for quantized caches (`qwen4exp.cpp:968-977, 1010-1013`) and the fused-op
   variants (`fused_dsv4_hc_pre/post`, `fused_top_k_mask`) were treated as numerically equivalent alternatives.
7. Recurrent memory with several sequences / `seq_cp` / state save-load: not specified here.
8. Replay details beyond section 9.4 (interaction of `rs_pend` with ubatch splitting of long batches, PLE row in
   replay mode) read only at the level shown.
9. Server glue: `slot.mem.seq_rm`, checkpoint fallback path, how request fields become template variables: not read;
   llama-server's own `draft-mtp` loop was not run (drafts were compared through the public MTP-context API).
10. FIM-token EOG ids unknown.
11. Video (13.4): the HF side was read, not run. Open: which of the two forms of 13.4's table the model was trained
    on (the wrapper around a video, the PLE token of a video cell); ffmpeg's scaler against torchvision's for
    frames that have to be resized.
12. Unsloth "UD" per-tensor type choices are taken from the header; nothing guarantees other quants of this model use
    the same types (e.g. fused vs split tensors, `ffn_gate_up_exps` merged form).

### 16.2 Parity test plan

Tools at origin/master: `examples/debug` (`llama-debug`: `--save-logits`, `--logits-output-dir`, `--tensor-filter REGEX`,
`--verbose` prints every named graph tensor; writes `llamacpp-<model>.bin/.txt`, `…-prompt.txt`, `…-tokens.bin`;
`examples/debug/README.md`), `examples/eval-callback` (`llama-eval-callback`: prints every op output),
`tools/tokenize` (`llama-tokenize`), `tools/server` (`POST /tokenize`, `/detokenize`, `/apply-template`,
`tools/server/server.cpp:206-208`; completion with `n_probs`), `examples/model-conversion/scripts/causal/compare-logits.py`,
`gguf-py/gguf/quants.py` (Python reference dequantizers), `tests/test-llama-archs.cpp` (mentions this arch).

Tensor names passed to the eval callback (name + layer index, `src/llama-graph.cpp:1814-1818`) that map 1:1 to this spec:

```
model.input_embed, ple_embd, ple_gate, ple_gated_value, ple_conv_out, hc_init,
hc_norm, hc_inject, hc_gate, hc_mixed, hc_combine, l_last                              (sections 3, 4)
linear_attn_qkvz, z, beta_sigmoid, a_softplus, gate, conv_output_raw, conv_output_silu,
q_conv_predelta, k_conv_predelta, state_predelta, attn_output, final_output, linear_attn_out   (section 5)
Qcur_full, Qcur_normed, Kcur_normed, Qcur, Kcur, Vcur, indexer_k_raw, indexer_pool_k_new, indexer_k, indexer_q,
indexer_score, indexer_top_k, indexer_sel, kqv_out, attn_pregate, gate_sigmoid, attn_gated, attn_output   (section 6)
ffn_moe_logits, ffn_moe_probs, ffn_moe_topk, ffn_moe_weights_norm, ffn_moe_gate, ffn_moe_up, ffn_moe_out,
ffn_shexp, shared_expert_gate_sigmoid, ffn_shexp_gated, ffn_out                         (section 7)
h_nextn, result_norm, result_output, mtp_tok_embd, mtp_hnorm, mtp_enorm, mtp_eh_proj   (sections 8, 9)
```
Stages:

1. **Container + dequant**: for a few rows of every type (token_embd Q5_K, PLE IQ4_NL, experts IQ4_XS/Q4_K, Q6_K head,
   Q8_0, BF16) compare the engine's dequantized floats with `gguf-py` — must be bit-exact.
2. **Tokenizer**: token-id equality with `llama-tokenize` / `/tokenize` on a corpus (ASCII, CJK, combining marks,
   digits, whitespace runs, text containing special-token strings with and without special parsing); template strings
   via `/apply-template` for the cases in section 12 (thinking on/off, tools, tool results, history with reasoning).
3. **PLE hash**: unit-test the row indices for hand-picked token triples incl. sequence start, EOS inside the window,
   and an image position (compare with the `ple_embd` tensor of a `llama-debug` run on a short prompt).
4. **Single-layer tensors**, short prompt (≤ 16 tokens), one ubatch, CPU and GPU reference runs with `--verbose
   --tensor-filter`: compare in graph order; first divergence localizes the bug. Start with `hc_init`, `hc_mixed-0`,
   `linear_attn_qkvz-0`, `conv_output_silu-0`, `attn_output-0`, `linear_attn_out-0`, `ffn_moe_topk-0`, `ffn_out-0`, `l_last-0`.
   The MoE expert ids (`ffn_moe_topk`) and, later, `indexer_top_k` should match as sets; values within tolerance (item 7).
5. **Logits**: `--save-logits` last-token logits; compare top-k ids and max abs / KL on several prompts; then token-by-token
   greedy generation equality for ≥ 256 tokens.
6. **Incremental = batch**: engine prefill in one batch vs token-by-token vs chunked must agree with itself and with
   llama.cpp (exercises GDN state, both conv windows, PLE predecessor lookup, indexer pooling at block boundaries).
7. **Long context**: > 2051 tokens (first point where the indexer changes results), then > 8k; compare `indexer_sel`.
8. **MTP**: compare draft tokens and acceptance counts with `llama-server --spec-type draft-mtp --spec-draft-n-max N`
   at temperature 0; verify that output text is identical with speculation on and off (rollback/replay correctness),
   including a forced-rejection case.
9. **Vision** (later): compare the 2048-dim image embeddings and the logits after an image prompt.

