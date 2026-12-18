//! Tensor contract of the UD-IQ4_XS kernels. Used only when opening a model
//! or inspecting a candidate with the CLI. Block 40 is the MTP block.

use GgmlType::*;
use gguf::{GgmlType, TensorInfo};

fn expected(name: &str) -> Option<(GgmlType, &'static [u64])> {
    let Some(block) = name.strip_prefix("blk.") else {
        return Some(match name {
            "token_embd.weight" => (Q5_K, &[2048, 248320]),
            "output.weight" => (Q6_K, &[2048, 248320]),
            "output_hc_norm.weight" => (F32, &[8192]),
            "output_hc_down.weight" => (Q8_0, &[8192, 256]),
            "output_hc_up.weight" => (Q8_0, &[256, 8192]),
            _ => return None,
        });
    };
    let (number, role) = block.split_once('.')?;
    let i = number.parse::<u32>().ok()?;
    if i > 40 || (number.len() > 1 && number.starts_with('0')) || number.starts_with('+') {
        return None;
    }
    let mtp = i == 40;
    let attn = mtp || i % 4 == 3;
    let dense = if mtp { Q5_K } else { Q8_0 };
    Some(match role {
        "hc_attn_norm.weight" | "hc_ffn_norm.weight" => (F32, &[8192]),
        "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight" => (dense, &[8192, 260]),
        "hc_attn_up.weight" | "hc_ffn_up.weight" => (if mtp { Q5_K } else { Q6_K }, &[256, 8192]),
        "ffn_gate_inp.weight" => (F32, &[2048, 256]),
        "ffn_gate_inp_shexp.weight" => (F32, &[2048]),
        "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" => (dense, &[2048, 512]),
        "ffn_down_shexp.weight" => (dense, &[512, 2048]),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
            (if mtp { Q5_K } else { IQ4_XS }, &[2048, 512, 256])
        }
        "ffn_down_exps.weight" => (if mtp { Q5_K } else { Q4_K }, &[512, 2048, 256]),
        "attn_q.weight" if attn => (dense, &[2048, 8192]),
        "attn_k.weight" | "attn_v.weight" if attn => (dense, &[2048, 512]),
        "attn_output.weight" if attn => (dense, &[4096, 2048]),
        "attn_k_norm.weight" | "attn_q_norm.weight" if attn => (F32, &[256]),
        "indexer.k_norm.weight" | "indexer.q_norm.weight" if attn => (F32, &[128]),
        "indexer.k_proj.weight" if attn => (BF16, &[2048, 128]),
        "indexer.q_proj.weight" if attn => (BF16, &[2048, 512]),
        "attn_qkv_gate.weight" if !attn => (Q5_K, &[2048, 12288]),
        "ssm_a" | "ssm_dt.bias" if !attn => (F32, &[32]),
        "ssm_beta_alpha.weight" if !attn => (Q8_0, &[2048, 64]),
        "ssm_conv1d.weight" if !attn => (F32, &[4, 8192]),
        "ssm_norm.weight" if !attn => (F32, &[128]),
        "ssm_out.weight" if !attn => (Q8_0, &[4096, 2048]),
        "ple_key.weight" if i == 1 => (BF16, &[2048, 8192]),
        "ple_value.weight" if i == 1 => (BF16, &[2048, 2048]),
        "ple_conv1d.weight" if i == 1 => (F16, &[4, 8192]),
        "ple_norm_conv.weight" | "ple_norm_query.weight" | "ple_norm_key.weight" if i == 1 => {
            (F32, &[8192])
        }
        "nextn.eh_proj.weight" if mtp => (Q5_K, &[4096, 2048]),
        "nextn.enorm.weight" if mtp => (F32, &[2048]),
        "nextn.hc_head_norm.weight" | "nextn.hnorm.weight" if mtp => (F32, &[8192]),
        "nextn.hc_head_down.weight" if mtp => (Q5_K, &[8192, 256]),
        "nextn.hc_head_up.weight" if mtp => (Q5_K, &[256, 8192]),
        _ => return None,
    })
}

/// Difference from the current kernel layout, with human-readable shard numbering.
pub fn mismatch(t: &TensorInfo) -> Option<String> {
    if t.name == crate::ngram::NAME {
        return crate::ngram::mismatch(t);
    }
    let Some((ty, dims)) = expected(&t.name) else {
        return Some(format!("unexpected tensor {:?}", t.name));
    };
    (t.ty != ty || t.dims != dims || t.shard != 0).then(|| {
        format!(
            "{:?}: {} {:?} in shard {}, expected {ty} {dims:?} in shard 1",
            t.name,
            t.ty,
            t.dims,
            t.shard + 1,
        )
    })
}

#[test]
fn same_counts_do_not_imply_the_same_layout() {
    let mut trunk = TensorInfo {
        name: "blk.0.ffn_up_exps.weight".into(),
        dims: vec![2048, 512, 256],
        shard: 0,
        offset: 0,
        ty: IQ4_XS,
    };
    let mut draft = TensorInfo {
        name: "blk.40.ffn_up_exps.weight".into(),
        ty: Q5_K,
        ..trunk.clone()
    };
    assert!(mismatch(&trunk).is_none() && mismatch(&draft).is_none());
    std::mem::swap(&mut trunk.ty, &mut draft.ty);
    assert!(mismatch(&trunk).is_some() && mismatch(&draft).is_some());
    trunk.ty = IQ4_XS;
    trunk.dims.swap(0, 1);
    assert!(mismatch(&trunk).is_some());
    trunk.dims.swap(0, 1);
    trunk.shard = 1;
    assert!(mismatch(&trunk).is_some());
}
