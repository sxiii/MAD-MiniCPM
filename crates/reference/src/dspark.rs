//! CPU reference for the MiniCPM-V 4.7 DSpark drafter (GGUF arch `dflash`, finetune
//! `35b-DSpark`), mirroring llama.cpp `src/models/dspark.cpp` + `dflash.cpp`:
//!
//! - no own embedding / LM head (the target's), no conv, no selector, no RNN;
//! - KV: the target layer inputs of [4, 12, 20, 28, 36] → `fc` → `enc.output_norm` → per layer
//!   `K = rope(k_norm(attn_k · g))`, `V = attn_v · g`, written at the committed token's position;
//! - block: anchor at `pos0` + 14 × mask (248076) through 5 plain transformer layers,
//!   non-causal within the block, kq_scale 1/16;
//! - rope: llama.cpp classifies the drafter as MROPE (`dflash.rope.dimension_sections = [128,0,0,0]`,
//!   degenerate M-RoPE for the target), but with no `rope.dimension_count` key `n_rot` = head dim
//!   (256) and every section below `sections[0]` reads the temporal position — i.e. plain full-head
//!   NEOX rope: pairs (m, m + rope_dim/2), theta_m = pos·base^(−2m/rope_dim), base 1e7;
//! - logits: the target LM head per column + the Markov bias chain (greedy). `sample_from_anchor`
//!   → `i_draft_beg = 0`: **every** slot (incl. the anchor's bonus slot 0) gets the Markov bias,
//!   `prev` starts at the anchor token; confidence head on `[hidden_i ; markov_i]`.

use super::ops;
use super::ops::Act;
use model::{minicpm::MiniWeights, View};

pub const R: usize = 256; // markov rank
pub const BLOCK: usize = 15; // anchor + 14 masked
pub const N_KV: usize = 2;
pub const HEAD: usize = 256;
pub const N_Q: usize = 8;
pub const TAPS: [usize; 5] = [4, 12, 20, 28, 36];

/// One drafter layer (dense, silu, no MoE).
pub struct DLayer {
    pub an: View,
    pub fnorm: View,
    pub q: View, // 2048 → 2048
    pub k: View, // 2048 → 512
    pub v: View, // 2048 → 512
    pub o: View, // 2048 → 2048
    pub qn: View,
    pub kn: View,
    pub gate: View, // 2048 → 6144
    pub up: View,
    pub down: View, // 6144 → 2048
}

pub struct DsparkWeights {
    pub model: gguf::Model,
    pub mask: u32,
    pub eps: f32,
    pub rope_base: f32,
    /// Rotated dims of the head NEOX rope: `rope.dimension_count` if present, else the head dim
    /// (llama.cpp `n_rot_full`). The MROPE sections of this GGUF only pick the position coordinate.
    pub rope_dim: usize,
    pub fc: View, // 10240 × 2048
    pub enc_n: View,
    pub out_n: View,
    pub layers: Vec<DLayer>,
    pub w1: View, // 256 × 248144 (row = vocab token → 256 markov dims)
    pub w2: Vec<f32>, // dequantised 256 × 248144, bias[v] = Σ_r w2[v·R + r]·m[r]
    pub conf_w: Vec<f32>, // 2304
    pub conf_b: f32,
}

impl DsparkWeights {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<DsparkWeights, model::Error> {
        let model = gguf::Model::open(path)?;
        if model.kv_str("general.architecture")? != "dflash" {
            return Err(model::Error("expected arch dflash".into()));
        }
        let kv = |k: &str| model.kv_u64(&format!("dflash.{k}")).map(|v| v as usize);
        if kv("block_size")? != BLOCK || kv("block_count")? != 5 || kv("embedding_length")? != 2048 {
            return Err(model::Error("unexpected dspark geometry".into()));
        }
        let tl: Vec<usize> = model
            .kv("dflash.target_layers")
            .and_then(|v| v.as_array())
            .ok_or_else(|| model::Error("target_layers".into()))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(u64::MAX) as usize)
            .collect();
        if tl != TAPS {
            return Err(model::Error(format!("target_layers {tl:?}")));
        }
        let get = |n: &str| -> Result<View, model::Error> {
            model
                .tensor(n)
                .map(View::whole)
                .ok_or_else(|| model::Error(format!("missing {n}")))
        };
        let mut layers = Vec::new();
        for il in 0..5 {
            let p = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(DLayer {
                an: get(&p("attn_norm"))?,
                fnorm: get(&p("ffn_norm"))?,
                q: get(&p("attn_q"))?,
                k: get(&p("attn_k"))?,
                v: get(&p("attn_v"))?,
                o: get(&p("attn_output"))?,
                qn: get(&p("attn_q_norm"))?,
                kn: get(&p("attn_k_norm"))?,
                gate: get(&p("ffn_gate"))?,
                up: get(&p("ffn_up"))?,
                down: get(&p("ffn_down"))?,
            });
        }
        let w2t = get("markov_w2.weight")?;
        let w2 = w2t.dequant(&model); // rows = vocab × 256
        let conf_w = get("conf_proj.weight")?.dequant(&model);
        let conf_b = get("conf_proj.bias")?.dequant(&model)[0];
        Ok(DsparkWeights {
            mask: model.kv_u64("tokenizer.ggml.mask_token_id")? as u32,
            eps: model.kv_f64("dflash.attention.layer_norm_rms_epsilon")? as f32,
            rope_base: model.kv_f64("dflash.rope.freq_base")? as f32,
            rope_dim: model
                .kv("dflash.rope.dimension_count")
                .and_then(|v| v.as_u64())
                .unwrap_or(model.kv_u64("dflash.attention.key_length")? as u64) as usize,
            fc: get("fc.weight")?,
            enc_n: get("enc.output_norm.weight")?,
            out_n: get("output_norm.weight")?,
            layers,
            w1: get("markov_w1.weight")?,
            w2,
            conf_w,
            conf_b,
            model,
        })
    }
}

/// Injected context KV: per layer, one `[k(2×256) | v(2×256)]` row per committed position.
#[derive(Default)]
pub struct DsparkState {
    pub kv: Vec<Vec<[f32; N_KV * 2 * HEAD]>>,
}

pub struct DsparkOut {
    pub proposals: Vec<u32>,
    pub conf: Vec<f32>,
}

pub struct Dspark<'a> {
    pub w: &'a DsparkWeights,
}

impl<'a> Dspark<'a> {
    fn mm(&self, v: &View, x: &[f32]) -> Vec<f32> {
        ops::matmul(&self.w.model, v, x, Act::F32)
    }
    fn vecf(&self, v: &View) -> Vec<f32> {
        v.dequant(&self.w.model)
    }

    /// Inject one committed token's target features (concat of the 5 taps, tap order) at `pos`.
    pub fn inject(&self, st: &mut DsparkState, feats: &[f32], pos: u64) {
        assert_eq!(feats.len(), 5 * 2048);
        let g0 = self.mm(&self.w.fc, feats);
        let g = ops::rms_norm(&g0, Some(&self.vecf(&self.w.enc_n)), self.w.eps);
        let rc = ops::rope_cache(pos as f32, self.w.rope_dim, self.w.rope_base);
        for (il, l) in self.w.layers.iter().enumerate() {
            if st.kv.len() <= il {
                st.kv.resize(self.w.layers.len(), Vec::new());
            }
            if st.kv[il].len() <= pos as usize {
                st.kv[il].resize(pos as usize + 1, [0.0; N_KV * 2 * HEAD]);
            }
            let row = &mut st.kv[il][pos as usize];
            let mut k = self.mm(&l.k, &g);
            let v = self.mm(&l.v, &g);
            let kn = self.vecf(&l.kn);
            for h in 0..N_KV {
                let r = ops::rms_norm(&k[h * HEAD..(h + 1) * HEAD], Some(&kn), self.w.eps);
                k[h * HEAD..(h + 1) * HEAD].copy_from_slice(&r);
                ops::rope_apply(&mut k[h * HEAD..(h + 1) * HEAD], &rc);
            }
            row[..k.len()].copy_from_slice(&k);
            row[k.len()..].copy_from_slice(&v);
        }
    }

    /// Draft one block: `anchor` at `pos0`, masks at `pos0 + 1..`. Returns 15 proposals
    /// (slot 0 = the anchor's bonus) and per-slot confidence.
    pub fn propose(&self, st: &DsparkState, tgt: &MiniWeights, anchor: u32, pos0: u64) -> DsparkOut {
        self.propose_trace(st, tgt, anchor, pos0, &mut Vec::new())
    }

    /// [`Dspark::propose`] also recording each layer's `l_out` (BLOCK × 2048) for parity bisection.
    pub fn propose_trace(
        &self,
        st: &DsparkState,
        tgt: &MiniWeights,
        anchor: u32,
        pos0: u64,
        l_outs: &mut Vec<Vec<f32>>,
    ) -> DsparkOut {
        let w = self.w;
        // inputs: anchor + 14 mask rows of the target embedding
        let emb = tgt.token_embd.dequant_rows(&tgt.model, anchor as u64, 1);
        let mask = tgt.token_embd.dequant_rows(&tgt.model, w.mask as u64, 1);
        let mut x: Vec<Vec<f32>> = vec![mask; BLOCK];
        x[0] = emb;
        let rcs: Vec<Vec<(f32, f32)>> = (0..BLOCK as u64)
            .map(|i| ops::rope_cache((pos0 + i) as f32, w.rope_dim, w.rope_base))
            .collect();

        // per layer: q/k/v with norms + rope for the block, then attention over ctx + block
        for (il, l) in w.layers.iter().enumerate() {
            let kv = &st.kv[il];
            let ctx = kv.len();
            let an = self.vecf(&l.an);
            let qn = self.vecf(&l.qn);
            let kn = self.vecf(&l.kn);
            let mut q_all = vec![0f32; BLOCK * N_Q * HEAD];
            let mut k_all = vec![0f32; BLOCK * N_KV * HEAD];
            let mut v_all = vec![0f32; BLOCK * N_KV * HEAD];
            for i in 0..BLOCK {
                let xn = ops::rms_norm(&x[i], Some(&an), w.eps);
                let q = self.mm(&l.q, &xn);
                let k = self.mm(&l.k, &xn);
                let v = self.mm(&l.v, &xn);
                for h in 0..N_Q {
                    let r = ops::rms_norm(&q[h * HEAD..(h + 1) * HEAD], Some(&qn), w.eps);
                    q_all[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD].copy_from_slice(&r);
                    ops::rope_apply(
                        &mut q_all[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD],
                        &rcs[i],
                    );
                }
                for h in 0..N_KV {
                    let r = ops::rms_norm(&k[h * HEAD..(h + 1) * HEAD], Some(&kn), w.eps);
                    k_all[i * N_KV * HEAD + h * HEAD..i * N_KV * HEAD + (h + 1) * HEAD].copy_from_slice(&r);
                    ops::rope_apply(
                        &mut k_all[i * N_KV * HEAD + h * HEAD..i * N_KV * HEAD + (h + 1) * HEAD],
                        &rcs[i],
                    );
                    v_all[i * N_KV * HEAD + h * HEAD..i * N_KV * HEAD + (h + 1) * HEAD]
                        .copy_from_slice(&v[h * HEAD..(h + 1) * HEAD]);
                }
            }
            // attention: non-causal within the block, causal on the injected ctx cells
            let scale = 1.0 / (HEAD as f32).sqrt();
            let mut attn_out = vec![0f32; BLOCK * N_Q * HEAD];
            for i in 0..BLOCK {
                for h in 0..N_Q {
                    let hk = h / (N_Q / N_KV);
                    let q = &q_all[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD];
                    // scores over ctx cells then block cells (all 15, non-causal)
                    let mut scores = Vec::with_capacity(ctx + BLOCK);
                    for p in 0..ctx {
                        let k = &kv[p];
                        scores.push(dot(q, &k[hk * HEAD..(hk + 1) * HEAD]) * scale);
                    }
                    for j in 0..BLOCK {
                        let k = &k_all[j * N_KV * HEAD + hk * HEAD..j * N_KV * HEAD + (hk + 1) * HEAD];
                        scores.push(dot(q, k) * scale);
                    }
                    let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
                    let mut sum = 0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    let mut acc = [0f32; HEAD];
                    for (j, p) in scores.iter().enumerate() {
                        let p = p * inv;
                        let v = if j < ctx {
                            &kv[j][N_KV * HEAD + hk * HEAD..N_KV * HEAD + (hk + 1) * HEAD]
                        } else {
                            let b = j - ctx;
                            &v_all[b * N_KV * HEAD + hk * HEAD..b * N_KV * HEAD + (hk + 1) * HEAD]
                        };
                        for (a, &vi) in acc.iter_mut().zip(v) {
                            *a += p * vi;
                        }
                    }
                    attn_out[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD]
                        .copy_from_slice(&acc);
                }
            }
            // output projection + residual + ffn + residual
            for i in 0..BLOCK {
                let o = self.mm(&l.o, &attn_out[i * N_Q * HEAD..(i + 1) * N_Q * HEAD]);
                for (xi, &oi) in x[i].iter_mut().zip(&o) {
                    *xi += oi;
                }
                let p = ops::rms_norm(&x[i], Some(&self.vecf(&l.fnorm)), w.eps);
                let gate = self.mm(&l.gate, &p);
                let up = self.mm(&l.up, &p);
                let gi: Vec<f32> = gate.iter().zip(&up).map(|(&a, &b)| ops::silu(a) * b).collect();
                let down = self.mm(&l.down, &gi);
                for (xi, &di) in x[i].iter_mut().zip(&down) {
                    *xi += di;
                }
            }
            l_outs.push(x.concat()); // BLOCK × 2048, layer order
        }
        // final norm → hidden; target LM head per column (chunked over the vocab)
        let mut hids = Vec::with_capacity(BLOCK);
        for i in 0..BLOCK {
            hids.push(ops::rms_norm(&x[i], Some(&self.vecf(&w.out_n)), w.eps));
        }
        let out = &tgt.output;
        let n_vocab = out.rows as usize;
        let mut base = vec![0f32; BLOCK * n_vocab];
        const CH: u64 = 8192;
        let mut r0 = 0u64;
        while r0 < out.rows {
            let n = CH.min(out.rows - r0);
            let d = out.dequant_rows(&tgt.model, r0, n);
            for i in 0..BLOCK {
                for (o, row) in d.chunks(2048).enumerate() {
                    base[i * n_vocab + r0 as usize + o] = dot(row, &hids[i]);
                }
            }
            r0 += n;
        }

        // markov chain (greedy) + confidence; `sample_from_anchor` → slot 0 (the anchor's bonus)
        // is biased too, `prev` starts at the anchor (llama.cpp i_draft_beg = 0)
        let mut proposals = vec![0u32; BLOCK];
        let mut conf = vec![0f32; BLOCK];
        let mut prev = anchor as u64;
        for i in 0..BLOCK {
            let m = w.w1.dequant_rows(&w.model, prev, 1); // 256
            let col = &mut base[i * n_vocab..(i + 1) * n_vocab];
            // bias = w2 · m: w2 rows (vocab) × 256
            for (v, bv) in col.iter_mut().enumerate() {
                let mut acc = 0f32;
                for (r, &mr) in m.iter().enumerate() {
                    acc += w.w2[v * R + r] * mr;
                }
                *bv += acc;
            }
            let best = col
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            proposals[i] = best;
            prev = best as u64;
            let mut feat = Vec::with_capacity(2304);
            feat.extend_from_slice(&hids[i]);
            feat.extend_from_slice(&m);
            let c = ops::sigmoid(dot(&feat, &w.conf_w) + w.conf_b);
            conf[i] = c;
        }
        DsparkOut { proposals, conf }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}