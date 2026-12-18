//! LoRA adapters: `y += scale · B (Aᵀ x)` recorded after the plain `y = W x` of the four targeted
//! matrices (`attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down_exps`). The adapter GGUF carries
//! f16 `….weight.lora_a` / `….weight.lora_b` tensors next to the base model's own; [`weights::load_adapter`]
//! uploads them into the same [`DeviceWeights`], and the weight structs pick them up by name, so a
//! layer without an adapter tensor keeps its plain product. One kernel (`kernels/lora.comp`) serves
//! every layout: dense, columns (windows / prefill) and the routed hit lists (one matrix per slot).

use crate::weights::DeviceWeights;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

/// Push-constant block of `lora.comp` (96 bytes); strides in bytes, `x`/`y` strides in floats.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoraArgs {
    a: u64,
    b: u64,
    x: u64,
    y: u64,
    /// Device address of u32[slots] expert ids, or 0: the single dense matrix.
    ids: u64,
    a_stride: u64,
    b_stride: u64,
    x_stride: u32,
    y_stride: u32,
    /// Slots per input step (slot b reads `x + (b / x_div) · x_stride`); 0 means 1.
    x_div: u32,
    k: u32,
    rows: u32,
    rank: u32,
    slots: u32,
    scale: f32,
    pad: u32,
}
unsafe impl Args for LoraArgs {}

use crate::weights::DeviceTensor;

/// One dense adapter matrix: A and B on the device, the rank and the scale `alpha / rank`.
#[derive(Clone, Copy, Debug)]
pub struct LoraMat {
    pub a: u64,
    pub b: u64,
    pub rank: u32,
    pub scale: f32,
}

/// A per-expert adapter matrix: A_e and B_e `a_stride` / `b_stride` bytes apart.
#[derive(Clone, Copy, Debug)]
pub struct LoraExperts {
    pub a: u64,
    pub b: u64,
    pub a_stride: u64,
    pub b_stride: u64,
    pub rank: u32,
    pub scale: f32,
}

/// The adapter matrix of `base` (the full tensor name, e.g. `blk.4.attn_output.weight`), if the
/// loaded adapter has one: A is f16 `[k, rank]` (k innermost), B f16 `[rank, rows]` (rank innermost).
pub fn dense(w: &DeviceWeights, base: &str, k: u64, rows: u32) -> Option<LoraMat> {
    let (a, b) = pair(w, base)?;
    let (rank, scale) = check(w, a, b, k, rows as u64);
    Some(LoraMat {
        a: a.addr,
        b: b.addr,
        rank,
        scale,
    })
}

/// [`dense`] for a 3-D expert tensor of `n` matrices (`ffn_down_exps`): A `[k, rank, n]`, B
/// `[rank, rows, n]`; the strides are per expert.
pub fn experts(w: &DeviceWeights, base: &str, k: u64, rows: u32, n: u64) -> Option<LoraExperts> {
    let (a, b) = pair(w, base)?;
    let (rank, scale) = check(w, a, b, k, rows as u64);
    for t in [a, b] {
        assert_eq!(t.dims.len(), 3, "{base}: expected a 3-D adapter tensor");
        assert_eq!(t.dims[2], n, "{base}: expert count");
    }
    Some(LoraExperts {
        a: a.addr,
        b: b.addr,
        a_stride: a.bytes / n,
        b_stride: b.bytes / n,
        rank,
        scale,
    })
}

fn pair<'a>(w: &'a DeviceWeights, base: &str) -> Option<(&'a DeviceTensor, &'a DeviceTensor)> {
    let a = w.get(&format!("{base}.lora_a"))?;
    let b = w.get(&format!("{base}.lora_b"))?;
    Some((a, b))
}

/// Type and shape check of one A / B pair against the base matrix; returns the rank and the scale.
fn check(w: &DeviceWeights, a: &DeviceTensor, b: &DeviceTensor, k: u64, rows: u64) -> (u32, f32) {
    use gguf::GgmlType;
    assert_eq!(a.ty, GgmlType::F16, "{}: A must be f16", a.name);
    assert_eq!(b.ty, GgmlType::F16, "{}: B must be f16", b.name);
    assert_eq!(a.dims[0], k, "{}: A input dim", a.name);
    // B is [rank, rows] with rank innermost: every output row holds its rank values together.
    let rank = b.dims[0];
    assert_eq!(b.dims[1], rows, "{}: B output dim", b.name);
    assert!(
        (1..=8).contains(&rank),
        "{}: rank {rank} out of 1..=8",
        a.name
    );
    assert!(
        w.lora_alpha > 0.0,
        "{}: adapter loaded without its alpha",
        a.name
    );
    let rank = rank as u32;
    (rank, w.lora_alpha / rank as f32)
}

/// The compiled `lora.comp` pipeline of one kernel holder.
pub struct LoraKernels {
    lora: Kernel,
}

impl LoraKernels {
    pub fn new(gpu: &Gpu) -> Result<LoraKernels> {
        Ok(LoraKernels {
            lora: gpu.kernel("lora", kernels::LORA, 32, &[])?,
        })
    }

    pub fn destroy(self, gpu: &Gpu) {
        gpu.destroy_kernel(self.lora);
    }

    /// Records the increment for `slots` slots of one matrix layout: slot b reads input
    /// `x + (b / x_div) · x_stride` floats and updates `y + b · y_stride`.
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        r: &mut Recorder<'_>,
        a: u64,
        b: u64,
        a_stride: u64,
        b_stride: u64,
        rank: u32,
        scale: f32,
        x: u64,
        y: u64,
        k: u32,
        rows: u32,
        slots: u32,
        x_stride: u32,
        y_stride: u32,
        x_div: u32,
        ids: u64,
    ) {
        assert!(
            x.is_multiple_of(16) && y.is_multiple_of(16),
            "lora: 16-byte aligned buffers"
        );
        r.dispatch(
            &self.lora,
            [rows.div_ceil(256), slots, 1],
            &LoraArgs {
                a,
                b,
                x,
                y,
                ids,
                a_stride,
                b_stride,
                x_stride,
                y_stride,
                x_div,
                k,
                rows,
                rank,
                slots,
                scale,
                pad: 0,
            },
        );
    }

    /// [`LoraMat`] over `slots` columns: input `x + c · x_stride`, output `y + c · y_stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_mat(
        &self,
        r: &mut Recorder<'_>,
        m: &LoraMat,
        x: u64,
        y: u64,
        k: u32,
        rows: u32,
        slots: u32,
        x_stride: u32,
        y_stride: u32,
    ) {
        self.apply(
            r, m.a, m.b, 0, 0, m.rank, m.scale, x, y, k, rows, slots, x_stride, y_stride, 1, 0,
        );
    }

    /// [`LoraExperts`] over a routed hit list: slot b uses matrix `ids[b]` and input
    /// `x + (b / x_div) · x_stride` (the 8 hits of one column share their input).
    #[allow(clippy::too_many_arguments)]
    pub fn expert_mat(
        &self,
        r: &mut Recorder<'_>,
        m: &LoraExperts,
        x: u64,
        y: u64,
        k: u32,
        rows: u32,
        slots: u32,
        x_stride: u32,
        y_stride: u32,
        x_div: u32,
        ids: u64,
    ) {
        self.apply(
            r, m.a, m.b, m.a_stride, m.b_stride, m.rank, m.scale, x, y, k, rows, slots, x_stride,
            y_stride, x_div, ids,
        );
    }

    /// The two MoE down projections of one evaluation over `cols` columns: the shared expert
    /// (`matrix, input, output`) and the routed hit list (`matrix, input, output, ids`; slot b =
    /// column b / 8, hit b % 8, the 8 hits of one column share their input).
    pub fn moe(
        &self,
        r: &mut Recorder<'_>,
        sh: Option<(&LoraMat, u64, u64)>,
        ex: Option<(&LoraExperts, u64, u64, u64)>,
        cols: u32,
    ) {
        use crate::moe::{FF, N_USED};
        if let Some((l, x, y)) = sh {
            self.dense_mat(r, l, x, y, FF, 2048, cols, FF, 2048);
        }
        if let Some((l, x, y, ids)) = ex {
            self.expert_mat(r, l, x, y, FF, 2048, cols * N_USED, FF, 2048, 1, ids);
        }
    }
}
