//! MiniCPM-V 4.7 35B A3B (GGUF arch `qwen35moe`) weight loading.
//!
//! Separate from the qwen4exp path on purpose: this model has no hyper-connections, no PLE, no
//! sparse-attention indexer and no MTP block, so it gets its own typed views instead of branching
//! every qwen4exp struct. Spec and tensor map: `research/01-minicpmv47-spec.md` §2.
//!
//! Shapes are verified against the spec while loading; anything unexpected fails loudly.

use super::*;

/// Full-attention layer mixer (every 4th layer). Same fused q|gate layout as qwen4exp
/// (`attn_q` 8192 rows, per head [q 256 | gate 256]), but no indexer.
#[derive(Debug, Clone)]
pub struct MiniAttn {
    pub q_gate: View, // 8192 × 2048
    pub k: View,      // 512 × 2048
    pub v: View,      // 512 × 2048
    pub out: View,    // 4096 × 2048 (gated attn output 4096 -> 2048)
    pub q_norm: View, // [256]
    pub k_norm: View, // [256]
}
impl MiniAttn {
    pub fn q_head(&self, h: u64) -> View {
        self.q_gate.sub(512 * h, 256)
    }
    pub fn gate_head(&self, h: u64) -> View {
        self.q_gate.sub(512 * h + 256, 256)
    }
}

#[derive(Debug, Clone)]
pub enum MiniMixer {
    /// Gated delta net. Field shapes identical to the qwen4exp `Gdn` struct; built here from the
    /// separate GGUF tensors (`attn_qkv` 8192 = [q|k|v], `attn_gate` 4096, `ssm_beta`, `ssm_alpha`).
    Gdn(Gdn),
    Attn(MiniAttn),
}

#[derive(Debug, Clone)]
pub struct MiniLayer {
    pub il: usize,
    pub attn_norm: View,      // [2048]
    pub post_norm: View,      // [2048] applied to the post-residual before the FFN
    pub mixer: MiniMixer,
    pub moe: Moe,
}

pub struct MiniWeights {
    pub model: Model,
    pub cfg: Config,
    pub token_embd: View, // 248144 × 2048
    pub output_norm: View,
    pub output: View, // 248144 × 2048 (Q6_K)
    pub layers: Vec<MiniLayer>,
}

fn get(m: &Model, name: &str) -> Result<View> {
    m.tensor(name)
        .map(View::whole)
        .ok_or_else(|| Error(format!("missing tensor {name}")))
}

/// Verify rows × cols of a 2-D view, failing loudly with the tensor name.
fn shape(v: &View, rows: u64, cols: u64, what: &str) -> Result<()> {
    if v.rows != rows || v.cols() != cols {
        return Err(Error(format!(
            "{what}: {} is {}×{}, expected {rows}×{cols}",
            v.t.name,
            v.rows,
            v.cols()
        )));
    }
    Ok(())
}

fn vec_shape(v: &View, n: u64, what: &str) -> Result<()> {
    if v.rows != 1 || v.cols() != n {
        return Err(Error(format!(
            "{what}: {} is {}×{}, expected 1×{n}",
            v.t.name,
            v.rows,
            v.cols()
        )));
    }
    Ok(())
}

fn moe(m: &Model, il: usize) -> Result<Moe> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let experts = |name: &str, rows: u64, cols: u64| -> Result<Experts> {
        let t = m
            .tensor(&p(name))
            .ok_or_else(|| Error(format!("missing tensor {}", p(name))))?
            .clone();
        if t.dims.len() != 3 || t.dims[0] != cols || t.dims[1] != rows || t.dims[2] != 256 {
            return Err(Error(format!(
                "{}: expected {cols}×{rows}×256, got {:?}",
                p(name),
                t.dims
            )));
        }
        Ok(Experts {
            t,
            n_expert: 256,
            rows_per_expert: rows,
        })
    };
    Ok(Moe {
        router: get(m, &p("ffn_gate_inp.weight"))?,
        gate: experts("ffn_gate_exps.weight", 512, 2048)?,
        up: experts("ffn_up_exps.weight", 512, 2048)?,
        down: experts("ffn_down_exps.weight", 2048, 512)?,
        sh_gate_inp: get(m, &p("ffn_gate_inp_shexp.weight"))?,
        sh_gate: get(m, &p("ffn_gate_shexp.weight"))?,
        sh_up: get(m, &p("ffn_up_shexp.weight"))?,
        sh_down: get(m, &p("ffn_down_shexp.weight"))?,
    })
}

fn layer(m: &Model, cfg: &Config, il: usize) -> Result<MiniLayer> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let attn_norm = get(m, &p("attn_norm.weight"))?;
    let post_norm = get(m, &p("post_attention_norm.weight"))?;
    vec_shape(&attn_norm, 2048, &p("attn_norm.weight"))?;
    vec_shape(&post_norm, 2048, &p("post_attention_norm.weight"))?;
    let mixer = if cfg.is_recurrent(il) {
        let qkv = get(m, &p("attn_qkv.weight"))?;
        let z = get(m, &p("attn_gate.weight"))?;
        let beta = get(m, &p("ssm_beta.weight"))?;
        let alpha = get(m, &p("ssm_alpha.weight"))?;
        shape(&qkv, 8192, 2048, &p("attn_qkv.weight"))?;
        shape(&z, 4096, 2048, &p("attn_gate.weight"))?;
        shape(&beta, 32, 2048, &p("ssm_beta.weight"))?;
        shape(&alpha, 32, 2048, &p("ssm_alpha.weight"))?;
        let conv1d = get(m, &p("ssm_conv1d.weight"))?;
        let dt_bias = get(m, &p("ssm_dt.bias"))?;
        let a = get(m, &p("ssm_a"))?;
        let norm = get(m, &p("ssm_norm.weight"))?;
        let out = get(m, &p("ssm_out.weight"))?;
        shape(&conv1d, 8192, 4, &p("ssm_conv1d.weight"))?;
        vec_shape(&dt_bias, 32, &p("ssm_dt.bias"))?;
        vec_shape(&a, 32, &p("ssm_a"))?;
        vec_shape(&norm, 128, &p("ssm_norm.weight"))?;
        shape(&out, 2048, 4096, &p("ssm_out.weight"))?;
        MiniMixer::Gdn(Gdn {
            q: qkv.sub(0, 2048),
            k: qkv.sub(2048, 2048),
            v: qkv.sub(4096, 4096),
            qkv,
            z,
            beta,
            alpha,
            conv1d,
            dt_bias,
            a,
            norm,
            out,
        })
    } else {
        let a = MiniAttn {
            q_gate: get(m, &p("attn_q.weight"))?,
            k: get(m, &p("attn_k.weight"))?,
            v: get(m, &p("attn_v.weight"))?,
            out: get(m, &p("attn_output.weight"))?,
            q_norm: get(m, &p("attn_q_norm.weight"))?,
            k_norm: get(m, &p("attn_k_norm.weight"))?,
        };
        shape(&a.q_gate, 8192, 2048, &p("attn_q.weight"))?;
        shape(&a.k, 512, 2048, &p("attn_k.weight"))?;
        shape(&a.v, 512, 2048, &p("attn_v.weight"))?;
        shape(&a.out, 2048, 4096, &p("attn_output.weight"))?;
        vec_shape(&a.q_norm, 256, &p("attn_q_norm.weight"))?;
        vec_shape(&a.k_norm, 256, &p("attn_k_norm.weight"))?;
        MiniMixer::Attn(a)
    };
    Ok(MiniLayer {
        il,
        attn_norm,
        post_norm,
        mixer,
        moe: moe(m, il)?,
    })
}

impl MiniWeights {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<MiniWeights> {
        Self::from_gguf(Model::open(path)?)
    }

    pub fn from_gguf(model: Model) -> Result<MiniWeights> {
        let cfg = Config::from_gguf(&model)?;
        if !cfg.minicpm {
            return Err(Error(format!(
                "expected qwen35moe, got {}",
                model.kv_str("general.architecture").unwrap_or("?")
            )));
        }
        let token_embd = get(&model, "token_embd.weight")?;
        let output_norm = get(&model, "output_norm.weight")?;
        let output = get(&model, "output.weight")?;
        shape(&token_embd, cfg.vocab as u64, 2048, "token_embd.weight")?;
        vec_shape(&output_norm, 2048, "output_norm.weight")?;
        shape(&output, cfg.vocab as u64, 2048, "output.weight")?;
        let layers = (0..cfg.n_layer)
            .map(|il| layer(&model, &cfg, il))
            .collect::<Result<Vec<_>>>()?;
        Ok(MiniWeights {
            model,
            cfg,
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    /// Every tensor name referenced by the views (coverage: the file must hold nothing else).
    pub fn referenced_tensors(&self) -> std::collections::BTreeSet<String> {
        let mut s: std::collections::BTreeSet<String> =
            [&self.token_embd.t, &self.output_norm.t, &self.output.t]
                .iter()
                .map(|t| t.name.clone())
                .collect();
        for l in &self.layers {
            s.insert(l.attn_norm.t.name.clone());
            s.insert(l.post_norm.t.name.clone());
            let mo = &l.moe;
            for v in [
                &mo.router,
                &mo.sh_gate_inp,
                &mo.sh_gate,
                &mo.sh_up,
                &mo.sh_down,
            ] {
                s.insert(v.t.name.clone());
            }
            for e in [&mo.gate, &mo.up, &mo.down] {
                s.insert(e.t.name.clone());
            }
            match &l.mixer {
                MiniMixer::Gdn(g) => {
                    for v in [
                        &g.qkv, &g.z, &g.beta, &g.alpha, &g.conv1d, &g.dt_bias, &g.a, &g.norm,
                        &g.out,
                    ] {
                        s.insert(v.t.name.clone());
                    }
                }
                MiniMixer::Attn(a) => {
                    for v in [&a.q_gate, &a.k, &a.v, &a.out, &a.q_norm, &a.k_norm] {
                        s.insert(v.t.name.clone());
                    }
                }
            }
        }
        s
    }
}