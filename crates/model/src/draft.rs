//! The DFlash2 drafter (GGUF arch `dflash`, Unsloth's conversions of RadixArk's Qwen4-35B-A3B drafter):
//! hyperparameters and typed tensor views. TODO DF.
//!
//! The drafter has no embedding and no LM head: both are the target's. Its context is the target's own
//! hidden state: the inputs of `target_layers` (mean of the 4 hyper-connection streams), concatenated in
//! that order, go through `fc` and a norm and are written as K and V into every drafter layer.
//! Shapes and names follow llama.cpp `src/models/{dflash,dflash2}.cpp` (MIT).

use super::*;

#[derive(Debug, Clone)]
pub struct DraftConfig {
    pub n_layer: usize,   // 5
    pub d: usize,         // 2048
    pub d_ff: usize,      // 6144
    pub n_head: usize,    // 16
    pub n_head_kv: usize, // 2
    pub head_dim: usize,  // 128
    /// Block length: the anchor plus `block - 1` masked positions.
    pub block: usize, // 8
    /// A query at position p reads context cells at positions > p - window.
    pub window: usize, // 2048
    /// Target layers whose inputs form the features, in the order `fc` reads them.
    pub target_layers: Vec<usize>, // [20, 24, 28, 32, 36]
    pub conv_kernel: usize, // 2
    pub conv_group: usize, // 16 channels share one dynamic coefficient
    pub sel_rank: usize,  // 256
    pub sel_top_k: usize, // 16
    pub rope_base: f32,   // 1e7
    pub rms_eps: f32,     // 1e-6
    pub mask_token: u32,  // 248077
    pub vocab: usize,     // 248320
}

impl DraftConfig {
    /// Width of one feature row: `target_layers.len()` × the target's width.
    pub fn feat_width(&self) -> usize {
        self.target_layers.len() * self.d
    }
    pub fn conv_groups(&self) -> usize {
        self.d / self.conv_group
    }

    pub fn from_gguf(m: &Model) -> Result<DraftConfig> {
        let arch = m.kv_str("general.architecture")?;
        if arch != "dflash" {
            return Err(Error(format!("architecture {arch}, expected dflash")));
        }
        let a = |k: &str| m.kv_u64(&format!("dflash.{k}")).map(|v| v as usize);
        let arr = |k: &str| {
            m.kv(&format!("dflash.{k}"))
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error(format!("missing array dflash.{k}")))
        };
        let c = DraftConfig {
            n_layer: a("block_count")?,
            d: a("embedding_length")?,
            d_ff: a("feed_forward_length")?,
            n_head: a("attention.head_count")?,
            n_head_kv: a("attention.head_count_kv")?,
            head_dim: a("attention.key_length")?,
            block: a("block_size")?,
            window: a("attention.sliding_window")?,
            target_layers: arr("target_layers")?
                .iter()
                .map(|v| v.as_u64().map(|v| v as usize))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Error("dflash.target_layers: non-integer".into()))?,
            conv_kernel: a("conv_kernel_size")?,
            conv_group: a("conv_group_size")?,
            sel_rank: a("selector_rank")?,
            sel_top_k: a("selector_top_k")?,
            rope_base: m.kv_f64("dflash.rope.freq_base")? as f32,
            rms_eps: m.kv_f64("dflash.attention.layer_norm_rms_epsilon")? as f32,
            mask_token: m.kv_u64("tokenizer.ggml.mask_token_id")? as u32,
            vocab: m
                .tensor("selector_successor.weight")
                .map(|t| t.n_rows() as usize)
                .ok_or_else(|| Error("missing tensor selector_successor.weight".into()))?,
        };
        // what the engine's drafter code is written for; anything else is another model
        let causal = m
            .kv("dflash.attention.causal")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let all_windowed = arr("attention.sliding_window_pattern")?
            .iter()
            .all(|v| v.as_bool() == Some(true));
        let sections = arr("rope.dimension_sections")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(u64::MAX))
            .collect::<Vec<_>>();
        let logit_scale = m.kv("dflash.logit_scale").and_then(|v| v.as_f64());
        let ok = c.n_layer == 5
            && c.d == 2048
            && c.d_ff == 6144
            && c.n_head == 16
            && c.n_head_kv == 2
            && c.head_dim == 128
            && a("attention.value_length")? == 128
            && a("rope.dimension_count")? == 128
            && c.block == 8
            && c.window == 2048
            && c.target_layers == [20, 24, 28, 32, 36]
            && c.conv_kernel == 2
            && c.conv_group == 16
            && c.sel_rank == 256
            && c.sel_top_k == 16
            && c.vocab == 248_320
            && causal
            && all_windowed
            && sections == [64, 0, 0, 0]
            && logit_scale.is_none_or(|s| s == 1.0);
        if !ok {
            return Err(Error(format!(
                "not the Qwen4-35B-A3B DFlash2 drafter this engine is written for: {c:?}, causal \
                 {causal}, windowed {all_windowed}, rope sections {sections:?}, logit scale \
                 {logit_scale:?}"
            )));
        }
        Ok(c)
    }
}

#[derive(Debug, Clone)]
pub struct DraftLayer {
    pub attn_norm: View,
    pub q: View,      // 2048 × 2048
    pub k: View,      // 256 × 2048
    pub v: View,      // 256 × 2048
    pub out: View,    // 2048 × 2048
    pub q_norm: View, // 128
    pub k_norm: View, // 128
    pub ffn_norm: View,
    pub gate: View, // 6144 × 2048
    pub up: View,   // 6144 × 2048
    pub down: View, // 2048 × 6144
    /// `[2048, kernel, side]` f32: `base[c + 2048 (tap + kernel · side)]`.
    pub attn_conv_base: View,
    /// 512 × 2048: row `g + groups (tap + kernel · side)`.
    pub attn_conv_proj: View,
    pub ffn_conv_base: View,
    pub ffn_conv_proj: View,
}

pub struct DraftWeights {
    pub model: Model,
    pub cfg: DraftConfig,
    pub fc: View,       // 2048 × 10240
    pub enc_norm: View, // 2048
    pub out_norm: View, // 2048
    /// 256 × 2048: the gate of the pair score from the drafter's final hidden row.
    pub sel_hidden: View,
    /// vocab × 256: one row per predecessor token.
    pub sel_pred: View,
    /// vocab × 256: one row per successor token.
    pub sel_succ: View,
    pub layers: Vec<DraftLayer>,
}

impl DraftWeights {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<DraftWeights> {
        let model = Model::open(path)?;
        let cfg = DraftConfig::from_gguf(&model)?;
        let get = |name: &str, rows: usize, cols: usize| -> Result<View> {
            let t = model
                .tensor(name)
                .ok_or_else(|| Error(format!("missing tensor {name}")))?;
            let v = View::whole(t);
            if v.rows as usize != rows || v.cols() as usize != cols {
                return Err(Error(format!(
                    "{name}: {} × {}, expected {rows} × {cols}",
                    v.rows,
                    v.cols()
                )));
            }
            Ok(v)
        };
        let (d, ff, hd) = (cfg.d, cfg.d_ff, cfg.head_dim);
        let kv = cfg.n_head_kv * hd;
        let proj = 2 * cfg.conv_kernel * cfg.conv_groups();
        let layers = (0..cfg.n_layer)
            .map(|il| {
                let p = |s: &str| format!("blk.{il}.{s}");
                Ok(DraftLayer {
                    attn_norm: get(&p("attn_norm.weight"), 1, d)?,
                    q: get(&p("attn_q.weight"), cfg.n_head * hd, d)?,
                    k: get(&p("attn_k.weight"), kv, d)?,
                    v: get(&p("attn_v.weight"), kv, d)?,
                    out: get(&p("attn_output.weight"), d, cfg.n_head * hd)?,
                    q_norm: get(&p("attn_q_norm.weight"), 1, hd)?,
                    k_norm: get(&p("attn_k_norm.weight"), 1, hd)?,
                    ffn_norm: get(&p("ffn_norm.weight"), 1, d)?,
                    gate: get(&p("ffn_gate.weight"), ff, d)?,
                    up: get(&p("ffn_up.weight"), ff, d)?,
                    down: get(&p("ffn_down.weight"), d, ff)?,
                    attn_conv_base: get(&p("attn_conv_base"), 2 * cfg.conv_kernel, d)?,
                    attn_conv_proj: get(&p("attn_conv_proj.weight"), proj, d)?,
                    ffn_conv_base: get(&p("ffn_conv_base"), 2 * cfg.conv_kernel, d)?,
                    ffn_conv_proj: get(&p("ffn_conv_proj.weight"), proj, d)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let n_named = 6 + 15 * cfg.n_layer;
        if model.tensors().len() != n_named {
            return Err(Error(format!(
                "{} tensors in the drafter file, expected {n_named}",
                model.tensors().len()
            )));
        }
        Ok(DraftWeights {
            fc: get("fc.weight", d, cfg.feat_width())?,
            enc_norm: get("enc.output_norm.weight", 1, d)?,
            out_norm: get("output_norm.weight", 1, d)?,
            sel_hidden: get("selector_hidden.weight", cfg.sel_rank, d)?,
            sel_pred: get("selector_predecessor.weight", cfg.vocab, cfg.sel_rank)?,
            sel_succ: get("selector_successor.weight", cfg.vocab, cfg.sel_rank)?,
            layers,
            cfg,
            model,
        })
    }
}
