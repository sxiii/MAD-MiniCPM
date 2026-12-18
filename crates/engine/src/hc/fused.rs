//! Fused hyper-connection path (down / up kernels with the mixer folded in).

use super::*;

/// Push block of `inc/hc_down.glsl`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DownArgs {
    pub(crate) res: u64,
    pub(crate) outv: u64,
    pub(crate) inj: u64,
    pub(crate) gamma: u64,
    pub(crate) w: u64,
    pub(crate) part: u64,
    pub(crate) counter: u64,
    pub(crate) fin: u64,
    pub(crate) row_bytes: u32,
    pub(crate) units: u32,
    pub(crate) rows: u32,
    pub(crate) eps: f32,
}
unsafe impl Args for DownArgs {}

/// Push block of `inc/hc_up.glsl`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct UpArgs {
    pub(crate) fin: u64,
    pub(crate) w: u64,
    pub(crate) res: u64,
    pub(crate) outv: u64,
    pub(crate) inj: u64,
    pub(crate) gamma: u64,
    pub(crate) pad0: u64,
    pub(crate) res_out: u64,
    pub(crate) mixed: u64,
    pub(crate) inj_out: u64,
    pub(crate) row_bytes: u32,
    pub(crate) units: u32,
    pub(crate) rows_down: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for UpArgs {}

/// Scratch of the fused mixer (16-byte aligned).
#[derive(Clone, Copy, Debug)]
pub struct HcFusedScratch {
    /// f32[16 × 260 + 16]: per-slice partial down projections, then per-slice Σ r²
    pub part: u64,
    /// u32 workgroup counter of part A; must be 0 before the first use (part A leaves it at 0)
    pub counter: u64,
    /// f32[264]: lo[256] | inject[4] | stream scales[4], written by part A's last workgroup
    pub fin: u64,
}

impl HcFusedScratch {
    pub const BYTES: [u64; 3] = [(16 * 260 + 16) * 4, 16, 264 * 4];
}

/// The previous sublayer's output to fold in: `res[:, s] += out · 2 sigmoid(inj[s])`.
#[derive(Clone, Copy, Debug)]
pub struct Combine {
    pub out: u64,
    pub inj: u64,
}

/// Fused mixer (TODO 5.2): 2 dispatches instead of 6 (norm, down, act, up, mix, and the previous combine).
/// Part A: [combine] + stream norm + down(+inject) mat-vec split over K by stream (`hc_down_*`);
/// part B: partial sums + activation + up mat-vec + mix + residual write (`hc_up_*`).
/// With `cols` > 1 (verify window, TODO 6.3) every per-token buffer — residuals, sublayer output, inject
/// logits, mixed, and the scratch `part` / `fin` — holds `cols` copies back to back; the weights are read
/// once and each column gets the single-column arithmetic bit for bit.
pub struct HcFused {
    /// Pipelines, created on first use.
    kernels: std::cell::RefCell<Vec<(FusedKey, Kernel)>>,
    /// Kernel variant and shape of the Q8_0 part A / Q6_K part B ([`HcShape::from_env`]).
    pub shape: HcShape,
}

/// Pipeline key of the fused mixer: (part A?, weight type, columns, shape).
type FusedKey = (bool, GgmlType, u32, HcShape);

/// Which form of `hc_down_q8_0` / `hc_up_q6_k` runs, and its rows per workgroup (TODO K5). Both forms give
/// the same bits (`--test hc hc_xp_same_bits`); only the time differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcShape {
    /// `HC_XP=1`: the first forms (`kernels/xp_hc_down_q8_0.comp`, `xp_hc_up_q6_k.comp`), which wait for
    /// one memory round trip after another; `down_g` row groups for part A.
    pub xp: bool,
    /// `HC_DOWN_RPG`: rows per workgroup of the new part A (1 … 8; 4 = 65 workgroups for 260 rows, picked
    /// in TODO K5: 6 rows were 43–128 µs per window slower, 3 rows slower at one column, 7 and 8 spill at
    /// 4 columns).
    pub down_rpg: u32,
    /// `HC_DOWN_G`: row groups of the first form's part A.
    pub down_g: u32,
    /// `HC_PLAIN=1` (TODO K8): the decoder records no fused kernel at all but the unfused mixer
    /// ([`Hc::record_mix`], [`Hc::record_combine`]), column by column. Not the same bits as the fused
    /// forms (another order of the sums); both match the CPU reference (`--test hc`).
    pub plain: bool,
}

impl HcShape {
    pub const DEFAULT: HcShape = HcShape {
        xp: false,
        down_rpg: 4,
        down_g: 44,
        plain: false,
    };

    /// The defaults with the environment's overrides, read once per process.
    pub fn from_env() -> HcShape {
        static S: std::sync::OnceLock<HcShape> = std::sync::OnceLock::new();
        *S.get_or_init(|| {
            let num = |n: &str, d: u32| {
                std::env::var(n)
                    .ok()
                    .map_or(d, |v| v.parse().unwrap_or_else(|_| panic!("{n}={v}")))
            };
            let d = HcShape::DEFAULT;
            let s = HcShape {
                xp: std::env::var("HC_XP").is_ok_and(|v| v != "0"),
                down_rpg: num("HC_DOWN_RPG", d.down_rpg),
                down_g: num("HC_DOWN_G", d.down_g),
                plain: std::env::var("HC_PLAIN").is_ok_and(|v| v != "0"),
            };
            s.check();
            s
        })
    }

    /// Panics on a shape the kernels cannot take.
    pub fn check(&self) {
        assert!(
            (1..=8).contains(&self.down_rpg),
            "HC_DOWN_RPG {}",
            self.down_rpg
        );
        assert!(
            (1..=260).contains(&self.down_g),
            "HC_DOWN_G {}",
            self.down_g
        );
    }
}

/// Positions per `hc_up` workgroup (`POS` in `inc/hc_up.glsl`).
const UP_POS: u32 = 4;
/// K slices of `hc_down` (`NSLICE`, 512 floats each).
const DOWN_SLICES: u32 = 16;

impl HcFused {
    pub fn new(gpu: &Gpu) -> Result<HcFused> {
        let hf = HcFused {
            kernels: std::cell::RefCell::new(Vec::new()),
            shape: HcShape::from_env(),
        };
        // the single-column pipelines of every type up front (the decode step uses them all)
        for ty in [GgmlType::Q8_0, GgmlType::Q5_K] {
            hf.kernel(gpu, true, ty, 1)?;
        }
        for ty in [GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::Q5_K] {
            hf.kernel(gpu, false, ty, 1)?;
        }
        Ok(hf)
    }

    /// Index of the pipeline for part A / B, weight type and column count (created on first use).
    fn kernel(&self, gpu: &Gpu, a: bool, ty: GgmlType, cols: u32) -> Result<usize> {
        assert!((1..=4).contains(&cols), "1..=4 columns");
        let sh = self.shape;
        let key = (a, ty, cols, sh);
        let mut ks = self.kernels.borrow_mut();
        if let Some(i) = ks.iter().position(|e| e.0 == key) {
            return Ok(i);
        }
        let (name, spv, k): (&'static str, &[u8], u64) = match (a, ty) {
            (true, GgmlType::Q8_0) if sh.xp => ("xp_hc_down_q8_0", kernels::XP_HC_DOWN_Q8_0, 512),
            (true, GgmlType::Q8_0) => ("hc_down_q8_0", kernels::HC_DOWN_Q8_0, 512),
            (true, GgmlType::Q5_K) => ("hc_down_q5_k", kernels::HC_DOWN_Q5_K, 512),
            (false, GgmlType::Q6_K) if sh.xp => ("xp_hc_up_q6_k", kernels::XP_HC_UP_Q6_K, 256),
            (false, GgmlType::Q6_K) => ("hc_up_q6_k", kernels::HC_UP_Q6_K, 256),
            (false, GgmlType::Q8_0) => ("hc_up_q8_0", kernels::HC_UP_Q8_0, 256),
            (false, GgmlType::Q5_K) => ("hc_up_q5_k", kernels::HC_UP_Q5_K, 256),
            _ => panic!("fused mixer: no kernel for {ty} (part A: {a})"),
        };
        let lpr = if a {
            down_lpr(ty)
        } else {
            crate::matvec::lanes_per_row((k / unit_weights(ty)) as u32)
        };
        // the new Q8_0 part A takes its rows per workgroup as constant 2
        let spec = [lpr, cols, sh.down_rpg];
        let n = if a && ty == GgmlType::Q8_0 && !sh.xp {
            3
        } else {
            2
        };
        ks.push((key, gpu.kernel(name, spv, 32, &spec[..n])?));
        Ok(ks.len() - 1)
    }

    /// Records the mixer on `res_in` (after folding in `comb`, if any): writes the combined residual to
    /// `res_out`, the mixed input to `mixed` [2048] and, if `w.n_inj > 0`, the inject logits to `inj_out`.
    /// `res_out` / `inj_out` must not alias `res_in` / `comb.inj`. Ends with the part-B writes; the
    /// caller places the barrier before consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        w: &MixerW,
        s: &HcFusedScratch,
        eps: f32,
        res_in: u64,
        comb: Option<Combine>,
        res_out: u64,
        mixed: u64,
        inj_out: u64,
    ) {
        self.record_cols(r, w, s, eps, res_in, comb, res_out, mixed, inj_out, 1);
    }

    /// [`HcFused::record`] for `cols` columns (1..=4): all buffers and the scratch hold `cols` copies
    /// back to back (`part`: 16 · (rows + 1) floats per column, `fin`: 264).
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols(
        &self,
        r: &mut Recorder<'_>,
        w: &MixerW,
        s: &HcFusedScratch,
        eps: f32,
        res_in: u64,
        comb: Option<Combine>,
        res_out: u64,
        mixed: u64,
        inj_out: u64,
        cols: u32,
    ) {
        self.part(
            r, w, s, eps, res_in, comb, res_out, mixed, inj_out, true, cols,
        );
        r.barrier();
        self.part(
            r, w, s, eps, res_in, comb, res_out, mixed, inj_out, false, cols,
        );
    }

    /// One half of [`HcFused::record`]: part A (`a = true`) or part B (micro-benchmarks).
    #[allow(clippy::too_many_arguments)]
    pub fn record_part(
        &self,
        r: &mut Recorder<'_>,
        w: &MixerW,
        s: &HcFusedScratch,
        eps: f32,
        res_in: u64,
        comb: Option<Combine>,
        res_out: u64,
        mixed: u64,
        inj_out: u64,
        a: bool,
    ) {
        self.part(r, w, s, eps, res_in, comb, res_out, mixed, inj_out, a, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn part(
        &self,
        r: &mut Recorder<'_>,
        w: &MixerW,
        s: &HcFusedScratch,
        eps: f32,
        res_in: u64,
        comb: Option<Combine>,
        res_out: u64,
        mixed: u64,
        inj_out: u64,
        a: bool,
        cols: u32,
    ) {
        let ty = if a { w.down_ty } else { w.up_ty };
        let idx = self
            .kernel(r.gpu(), a, ty, cols)
            .expect("fused mixer pipeline");
        let ks = self.kernels.borrow();
        let kern = &ks[idx].1;
        let (outv, inj) = comb.map_or((0, 0), |c| (c.out, c.inj));
        let rows = 256 + w.n_inj;
        if a {
            let lpr = down_lpr(w.down_ty);
            r.dispatch(
                kern,
                [
                    if w.down_ty == GgmlType::Q8_0 {
                        if self.shape.xp {
                            self.shape.down_g
                        } else {
                            rows.div_ceil(self.shape.down_rpg)
                        }
                    } else {
                        rows.div_ceil(256 / lpr)
                    },
                    if w.down_ty == GgmlType::Q8_0 {
                        1
                    } else {
                        DOWN_SLICES
                    },
                    1,
                ],
                &DownArgs {
                    res: res_in,
                    outv,
                    inj,
                    gamma: w.norm,
                    w: w.down,
                    part: s.part,
                    counter: s.counter,
                    fin: s.fin,
                    row_bytes: w.down_ty.row_bytes(8192) as u32,
                    units: (8192 / unit_weights(w.down_ty)) as u32,
                    rows,
                    eps,
                },
            );
            return;
        }
        assert!(res_out != res_in && (comb.is_none() || inj_out != inj));
        r.dispatch(
            kern,
            // hc_up_q6_k.comp takes 16 positions per workgroup, inc/hc_up.glsl UP_POS
            [
                2048 / if w.up_ty == GgmlType::Q6_K {
                    16
                } else {
                    UP_POS
                },
                1,
                1,
            ],
            &UpArgs {
                fin: s.fin,
                w: w.up,
                res: res_in,
                outv,
                inj,
                gamma: w.norm,
                pad0: 0,
                res_out,
                mixed,
                inj_out: if w.n_inj > 0 { inj_out } else { 0 },
                row_bytes: w.up_ty.row_bytes(256) as u32,
                units: (256 / unit_weights(w.up_ty)) as u32,
                rows_down: rows,
                pad: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        for (_, k) in self.kernels.into_inner() {
            gpu.destroy_kernel(k);
        }
    }
}

/// Lanes per row of part A: one lane per unit of a 512-wide K slice.
fn down_lpr(ty: GgmlType) -> u32 {
    crate::matvec::lanes_per_row((512 / unit_weights(ty)) as u32)
}
