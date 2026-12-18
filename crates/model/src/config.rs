//! Hyperparameters read from the GGUF metadata.

use super::*;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub n_embd: usize,        // 2048
    pub n_layer: usize,       // 40 trunk layers
    pub n_layer_total: usize, // 41 incl. MTP block (qwen4exp) / 40 (minicpm, no MTP)
    pub minicpm: bool,        // qwen35moe flavor (MiniCPM-V 4.7 35B A3B): no HC, no PLE, no indexer, no MTP
    pub n_head: usize,        // 16
    pub n_head_kv: usize,     // 2
    pub head_dim: usize,      // 256 (key and value length)
    pub rope_dims: usize,     // 64
    pub rope_sections: [usize; 4],
    pub rope_section_order: String, // "" for qwen4exp, "zyxt" for qwen35moe mrope
    pub rope_freq_base: f64,
    pub rms_eps: f32,
    pub n_expert: usize,            // 256
    pub n_expert_used: usize,       // 8
    pub expert_ff: usize,           // 512
    pub shared_ff: usize,           // 512
    pub ssm_conv_kernel: usize,     // 4
    pub ssm_state: usize,           // 128 (head dim of the delta net)
    pub ssm_groups: usize,          // 16 key heads
    pub ssm_dt_rank: usize,         // 32 value heads
    pub ssm_inner: usize,           // 4096
    pub hc: usize,                  // 4 hyper-connection streams
    pub hc_rank: usize,             // 256
    pub idx_heads: usize,           // 4
    pub idx_head_dim: usize,        // 128
    pub idx_top_k: usize,           // 2048
    pub compress_ratio: usize,      // 4
    pub recurrent: Vec<bool>,       // per trunk layer
    pub ple_layer: usize,           // 1
    pub ple_ngram: usize,           // 3
    pub ple_heads_per_ngram: usize, // 8
    pub ple_conv_kernel: usize,     // 4
    pub ple_dim: usize,             // 128
    pub ple_eos: u32,
    pub ple_image: u32,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab: Vec<u64>,
    pub vocab: usize, // 248320
    pub eos: u32,
    pub pad: u32,
    pub context_train: usize,
}

fn ints(m: &Model, k: &str) -> Result<Vec<u64>> {
    m.kv(k)
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("missing array {k}")))?
        .iter()
        .map(|v| v.as_u64().ok_or_else(|| Error(format!("{k}: non-integer"))))
        .collect()
}

impl Config {
    pub fn from_gguf(m: &Model) -> Result<Config> {
        let arch = m.kv_str("general.architecture")?;
        if arch == "qwen35moe" {
            return Self::from_gguf_minicpm(m);
        }
        if arch != "qwen4exp" {
            return Err(Error(format!(
                "architecture {arch}, expected qwen4exp or qwen35moe"
            )));
        }
        let a = |k: &str| m.kv_u64(&format!("qwen4exp.{k}")).map(|v| v as usize);
        let n_layer_total = a("block_count")?;
        let nextn = a("nextn_predict_layers")?;
        let rec: Vec<bool> = m
            .kv("qwen4exp.attention.recurrent_layers")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error("missing recurrent_layers".into()))?
            .iter()
            .map(|v| v.as_bool().unwrap_or(false))
            .collect();
        let sec = ints(m, "qwen4exp.rope.dimension_sections")?;
        let ple_layers = ints(m, "qwen4exp.ple.layers")?;
        let cr = ints(m, "qwen4exp.attention.compress_ratios")?;
        if nextn > n_layer_total
            || rec.len() < n_layer_total - nextn
            || sec.len() != 4
            || ple_layers.len() != 1
        {
            return Err(Error("invalid layer, RoPE or PLE metadata".into()));
        }
        let c = Config {
            n_embd: a("embedding_length")?,
            n_layer: n_layer_total - nextn,
            n_layer_total,
            minicpm: false,
            n_head: a("attention.head_count")?,
            n_head_kv: a("attention.head_count_kv")?,
            head_dim: a("attention.key_length")?,
            rope_dims: a("rope.dimension_count")?,
            rope_sections: [
                sec[0] as usize,
                sec[1] as usize,
                sec[2] as usize,
                sec[3] as usize,
            ],
            rope_section_order: String::new(),
            rope_freq_base: m.kv_f64("qwen4exp.rope.freq_base")?,
            rms_eps: m.kv_f64("qwen4exp.attention.layer_norm_rms_epsilon")? as f32,
            n_expert: a("expert_count")?,
            n_expert_used: a("expert_used_count")?,
            expert_ff: a("expert_feed_forward_length")?,
            shared_ff: a("expert_shared_feed_forward_length")?,
            ssm_conv_kernel: a("ssm.conv_kernel")?,
            ssm_state: a("ssm.state_size")?,
            ssm_groups: a("ssm.group_count")?,
            ssm_dt_rank: a("ssm.time_step_rank")?,
            ssm_inner: a("ssm.inner_size")?,
            hc: a("hyper_connection.count")?,
            hc_rank: a("hyper_connection.low_rank")?,
            idx_heads: a("attention.indexer.head_count")?,
            idx_head_dim: a("attention.indexer.key_length")?,
            idx_top_k: a("attention.indexer.top_k")?,
            compress_ratio: cr.iter().copied().find(|&v| v != 0).unwrap_or(0) as usize,
            recurrent: rec[..n_layer_total - nextn].to_vec(),
            ple_layer: ple_layers[0] as usize,
            ple_ngram: a("ple.ngram_size")?,
            ple_heads_per_ngram: a("ple.heads_per_ngram")?,
            ple_conv_kernel: a("ple.conv_kernel")?,
            ple_dim: a("embedding_length_per_layer_input")?,
            ple_eos: a("ple.eos_token_id")? as u32,
            ple_image: a("ple.image_token_id")? as u32,
            ple_multipliers: ints(m, "qwen4exp.ple.layer_multipliers")?,
            ple_head_offsets: ints(m, "qwen4exp.ple.head_offsets")?,
            ple_head_vocab: ints(m, "qwen4exp.ple.head_vocab_sizes")?,
            vocab: m
                .kv("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
            eos: m.kv_u64("tokenizer.ggml.eos_token_id")? as u32,
            pad: m.kv_u64("tokenizer.ggml.padding_token_id")? as u32,
            context_train: a("context_length")?,
        };
        c.check()?;
        Ok(c)
    }

    /// MiniCPM-V 4.7 35B A3B: GGUF arch `qwen35moe` (text backbone of MiniCPM-V 4.7).
    /// Same GDN + MoE geometry as qwen4exp, but no hyper-connections, no PLE, no sparse
    /// attention indexer, no MTP block (speculation comes from the DSpark draft model instead).
    /// Spec: `research/01-minicpmv47-spec.md`.
    fn from_gguf_minicpm(m: &Model) -> Result<Config> {
        let a = |k: &str| m.kv_u64(&format!("qwen35moe.{k}")).map(|v| v as usize);
        let n_layer_total = a("block_count")?;
        let rec: Vec<bool> = m
            .kv("qwen35moe.attention.recurrent_layers")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error("missing recurrent_layers".into()))?
            .iter()
            .map(|v| v.as_bool().unwrap_or(false))
            .collect();
        if rec.len() < n_layer_total {
            return Err(Error("recurrent_layers shorter than block_count".into()));
        }
        let sec = ints(m, "qwen35moe.rope.dimension_sections")?;
        if sec.len() != 4 {
            return Err(Error("invalid RoPE metadata".into()));
        }
        let c = Config {
            n_embd: a("embedding_length")?,
            n_layer: n_layer_total,
            n_layer_total,
            minicpm: true,
            n_head: a("attention.head_count")?,
            n_head_kv: a("attention.head_count_kv")?,
            head_dim: a("attention.key_length")?,
            rope_dims: a("rope.dimension_count")?,
            rope_sections: [
                sec[0] as usize,
                sec[1] as usize,
                sec[2] as usize,
                sec[3] as usize,
            ],
            rope_section_order: m
                .kv_str("qwen35moe.rope.section_order")
                .unwrap_or_default()
                .to_string(),
            rope_freq_base: m.kv_f64("qwen35moe.rope.freq_base")?,
            rms_eps: m.kv_f64("qwen35moe.attention.layer_norm_rms_epsilon")? as f32,
            n_expert: a("expert_count")?,
            n_expert_used: a("expert_used_count")?,
            expert_ff: a("expert_feed_forward_length")?,
            shared_ff: a("expert_shared_feed_forward_length")?,
            ssm_conv_kernel: a("ssm.conv_kernel")?,
            ssm_state: a("ssm.state_size")?,
            ssm_groups: a("ssm.group_count")?,
            ssm_dt_rank: a("ssm.time_step_rank")?,
            ssm_inner: a("ssm.inner_size")?,
            hc: 1,
            hc_rank: 0,
            idx_heads: 0,
            idx_head_dim: 0,
            idx_top_k: 0,
            compress_ratio: 0,
            recurrent: rec[..n_layer_total].to_vec(),
            ple_layer: usize::MAX,
            ple_ngram: 0,
            ple_heads_per_ngram: 0,
            ple_conv_kernel: 0,
            ple_dim: 0,
            ple_eos: u32::MAX,
            ple_image: u32::MAX,
            ple_multipliers: Vec::new(),
            ple_head_offsets: Vec::new(),
            ple_head_vocab: Vec::new(),
            vocab: m
                .kv("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
            eos: m.kv_u64("tokenizer.ggml.eos_token_id")? as u32,
            pad: m.kv_u64("tokenizer.ggml.padding_token_id")? as u32,
            context_train: a("context_length")?,
        };
        c.check()?;
        Ok(c)
    }

    /// This engine supports exactly one shape per flavor. Fail loudly on anything else.
    fn check(&self) -> Result<()> {
        let mut expect = vec![
            ("n_embd", self.n_embd, 2048),
            ("n_layer", self.n_layer, 40),
            ("n_head", self.n_head, 16),
            ("n_head_kv", self.n_head_kv, 2),
            ("head_dim", self.head_dim, 256),
            ("rope_dims", self.rope_dims, 64),
            ("n_expert", self.n_expert, 256),
            ("n_expert_used", self.n_expert_used, 8),
            ("expert_ff", self.expert_ff, 512),
            ("shared_ff", self.shared_ff, 512),
            ("ssm_conv_kernel", self.ssm_conv_kernel, 4),
            ("ssm_state", self.ssm_state, 128),
            ("ssm_groups", self.ssm_groups, 16),
            ("ssm_dt_rank", self.ssm_dt_rank, 32),
            ("ssm_inner", self.ssm_inner, 4096),
        ];
        if self.minicpm {
            expect.push(("n_layer_total", self.n_layer_total, 40));
            expect.push(("vocab", self.vocab, 248144));
        } else {
            expect.push(("n_layer_total", self.n_layer_total, 41));
            expect.extend([
                ("hc", self.hc, 4),
                ("hc_rank", self.hc_rank, 256),
                ("idx_heads", self.idx_heads, 4),
                ("idx_head_dim", self.idx_head_dim, 128),
                ("idx_top_k", self.idx_top_k, 2048),
                ("compress_ratio", self.compress_ratio, 4),
                ("ple_layer", self.ple_layer, 1),
                ("ple_ngram", self.ple_ngram, 3),
                ("ple_heads_per_ngram", self.ple_heads_per_ngram, 8),
                ("ple_dim", self.ple_dim, 128),
                ("vocab", self.vocab, 248320),
            ]);
        }
        for (k, got, want) in expect {
            if got != want {
                return Err(Error(format!(
                    "unsupported model: {k} = {got}, this engine needs {want}"
                )));
            }
        }
        for (i, &r) in self.recurrent.iter().enumerate() {
            if r != ((i + 1) % 4 != 0) {
                return Err(Error(format!("unsupported layer pattern at layer {i}")));
            }
        }
        if self.minicpm {
            return Ok(());
        }
        if self.ple_head_offsets.len() != 16
            || self.ple_head_vocab.len() != 16
            || self.ple_multipliers.len() != 3
            || self
                .ple_head_offsets
                .iter()
                .zip(&self.ple_head_vocab)
                .any(|(&start, &len)| {
                    len == 0
                        || start
                            .checked_add(len)
                            .is_none_or(|end| end > crate::ngram::ROWS)
                })
        {
            return Err(Error("unexpected PLE table geometry".into()));
        }
        Ok(())
    }

    pub fn is_recurrent(&self, il: usize) -> bool {
        il < self.n_layer && self.recurrent[il]
    }
}
