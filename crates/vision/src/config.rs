//! Hyperparameters of the mmproj file. Like `model::Config` this refuses anything but the expected tower.

use super::*;
use gguf::Model;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub patch: usize,    // 16
    pub merge: usize,    // 2: 2 × 2 patches per embedding
    pub width: usize,    // 1152
    pub ff: usize,       // 4304
    pub layers: usize,   // 27
    pub heads: usize,    // 16
    pub head_dim: usize, // 72
    pub proj: usize,     // 2048 = n_embd of the language model
    pub pos_side: usize, // 48: the learned position table is 48 × 48
    pub eps: f32,        // 1e-6
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// Limits of the token count per image (llama.cpp `set_limit_image_tokens(8, 4096)`).
pub const MIN_TOKENS: u32 = 8;
pub const MAX_TOKENS: u32 = 4096;

fn floats3(m: &Model, k: &str) -> Result<[f32; 3]> {
    let a = m
        .kv(k)
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("missing array {k}")))?;
    let v: Vec<f32> = a
        .iter()
        .filter_map(|v| v.as_f64())
        .map(|v| v as f32)
        .collect();
    v.try_into()
        .map_err(|_| Error(format!("{k}: expected 3 floats")))
}

impl Config {
    pub fn from_gguf(m: &Model) -> Result<Config> {
        let arch = m.kv_str("general.architecture")?;
        let proj_ty = m.kv_str("clip.projector_type")?;
        if arch != "clip" || proj_ty != "qwen3vl_merger" {
            return Err(Error(format!(
                "unsupported mmproj: architecture {arch}, projector {proj_ty}"
            )));
        }
        let u = |k: &str| -> Result<usize> { Ok(m.kv_u64(k)? as usize) };
        let width = u("clip.vision.embedding_length")?;
        let heads = u("clip.vision.attention.head_count")?;
        let pos = m
            .tensor("v.position_embd.weight")
            .ok_or_else(|| Error("missing v.position_embd.weight".into()))?;
        let c = Config {
            patch: u("clip.vision.patch_size")?,
            merge: u("clip.vision.spatial_merge_size")?,
            width,
            ff: u("clip.vision.feed_forward_length")?,
            layers: u("clip.vision.block_count")?,
            heads,
            head_dim: width / heads,
            proj: u("clip.vision.projection_dim")?,
            pos_side: (pos.n_rows() as f64).sqrt() as usize,
            eps: m.kv_f64("clip.vision.attention.layer_norm_epsilon")? as f32,
            mean: floats3(m, "clip.vision.image_mean")?,
            std: floats3(m, "clip.vision.image_std")?,
        };
        let gelu = m.kv("clip.use_gelu").and_then(|v| v.as_bool()) == Some(true);
        let deepstack = m
            .kv("clip.vision.is_deepstack_layers")
            .and_then(|v| v.as_array())
            .is_some_and(|a| a.iter().any(|v| v.as_bool() == Some(true)));
        let extra = ["v.pre_ln.weight", "v.class_embd", "v.blk.0.attn_q.weight"]
            .iter()
            .any(|n| m.tensor(n).is_some());
        let shape = (
            c.patch, c.merge, c.width, c.ff, c.layers, c.heads, c.proj, c.pos_side,
        );
        if shape != (16, 2, 1152, 4304, 27, 16, 2048, 48) || !gelu || deepstack || extra {
            return Err(Error(format!(
                "not the Qwen4-35B-A3B vision tower: {c:?}, gelu {gelu}, deepstack {deepstack}"
            )));
        }
        Ok(c)
    }

    /// Pixels per embedding side: 32.
    pub fn align(&self) -> usize {
        self.patch * self.merge
    }
}
