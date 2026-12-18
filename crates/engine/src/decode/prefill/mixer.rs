//! Chunk products and the hyper-connection mixer.

use super::*;

/// Experiments (TODO F18): `PF_SINGLE=a,b` puts these products of a split prefill on one f16 product
/// (the hi parts alone, the lo terms dropped): a name is a role label without `gemm_f16:` (`qkvz`,
/// `ssm_out`, `hc_down`, …) or its stem before `_` (`attn` = `attn_q` … `attn_out`, `sh`, `ple`, `mtp`,
/// `hc`), `exp_gu` / `exp_down` for the routed experts, `all` for every product.
pub(super) fn single_role(role: &str) -> bool {
    static S: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let names = S.get_or_init(|| {
        std::env::var("PF_SINGLE")
            .map(|v| v.split(',').map(str::to_string).collect())
            .unwrap_or_default()
    });
    let role = role.strip_prefix("gemm_f16:").unwrap_or(role);
    names.iter().any(|n| {
        n == "all"
            || n == role
            || role
                .strip_prefix(n.as_str())
                .is_some_and(|t| t.starts_with('_'))
    })
}

impl<'g> Decoder<'g> {
    /// Decode step of a product (nothing in exact mode).
    pub(super) fn pf_dec(&self, r: &mut Recorder<'g>, pf: &Prefill, p: &Prod) {
        if !pf.exact {
            pf.gemm.record_decode(r, p.ty, p.w, p.k, p.rows, p.wt);
        }
    }

    /// The product itself: the f16 GEMM, or in exact mode f32 mat-vecs over 4 tokens at a time.
    pub(super) fn pf_mul(&self, r: &mut Recorder<'g>, pf: &Prefill, p: &Prod, n: u32) {
        if !pf.exact {
            pf.gemm.hi_only.set(single_role(p.role));
            pf.gemm
                .record_mul(r, p.wt, p.rows, p.k, p.x16, p.x16_lo, n, p.c, p.cs);
            pf.gemm.hi_only.set(false);
            r.relabel(p.role);
            return;
        }
        for c0 in (0..n as u64).step_by(4) {
            self.k.mv.record_batch(
                r,
                p.ty,
                p.w,
                p.k as u64,
                p.rows,
                p.x32 + c0 * p.xs as u64 * 4,
                p.c + c0 * p.cs as u64 * 4,
                &Batch::cols(4, p.xs, p.cs),
            );
        }
    }

    /// The two-product kernels (TODO X1) for a dense product, if its type and shape have them: Q5_K as
    /// integer tiles with a scale per super-block and a min term.
    fn dense2<'a>(&self, pf: &'a Prefill, p: &Prod) -> Option<&'a ExpInt> {
        let ok = !pf.exact
            && !single_role(p.role)
            && pf.dense2
            && p.ty == GgmlType::Q5_K
            && p.k.is_multiple_of(256)
            && p.k <= 4096;
        pf.exp_int.as_ref().filter(|_| ok)
    }

    /// [`Decoder::pf_dec`] for a product that may take the two-product path: then the weights are decoded
    /// to integer tiles (the scales go where the lo tiles would be) and the input's sub-block sums are
    /// taken — `p.x32` must be complete when this is recorded (a barrier after its writer).
    pub(super) fn pf_dec2(&self, r: &mut Recorder<'g>, pf: &Prefill, p: &Prod, n: u32) {
        let Some(e) = self.dense2(pf, p) else {
            return self.pf_dec(r, pf, p);
        };
        let (kg, rows_pad) = (p.k / 16, gemm::pad(p.rows));
        r.dispatch(
            &e.dq5,
            [(rows_pad as u64 * kg as u64).div_ceil(256) as u32, 1, 1],
            &DqIArgs {
                w: p.w,
                dst: p.wt,
                par: p.wt + gemm::w_bytes(p.rows, p.k),
                row_bytes: p.ty.row_bytes(p.k as u64) as u32,
                rows: p.rows,
                rows_pad,
                kg,
                r: gemm::TILE,
                pad: 0,
            },
        );
        r.dispatch(
            &e.subsum,
            [(gemm::pad(n) * (p.k / 256) * 8).div_ceil(256), 1, 1],
            &SubsumArgs {
                x: p.x32,
                dst: pf.a.dsum,
                stride: p.xs,
                pairs: gemm::pad(n),
                nb: p.k / 256,
                pad: 0,
            },
        );
    }

    /// [`Decoder::pf_mul`] after [`Decoder::pf_dec2`].
    pub(super) fn pf_mul2(&self, r: &mut Recorder<'g>, pf: &Prefill, p: &Prod, n: u32) {
        let Some(e) = self.dense2(pf, p) else {
            return self.pf_mul(r, pf, p, n);
        };
        let (m, np) = (gemm::pad(p.rows), gemm::pad(n));
        assert!(p.cs >= m, "c_stride {} < padded rows {m}", p.cs);
        let tile = gemm::wave_tile(m, np, true);
        let (tm, tn) = tile;
        let kernel = &e.mul5[DENSE_TILES.iter().position(|t| *t == tile).unwrap()];
        r.dispatch(
            kernel,
            [(np / (16 * tn)).div_ceil(8), m / (16 * tm), 1],
            &MulIArgs {
                a: p.wt,
                b: p.x16,
                c: p.c,
                m,
                n: np,
                k: p.k,
                c_stride: p.cs,
                par: p.wt + gemm::w_bytes(p.rows, p.k),
                b_lo: p.x16_lo,
                s: pf.a.dsum,
            },
        );
    }

    /// Mixer of a chunk: update `res` in place with the pending combine and write `mixed` and the
    /// inject logits `inj_out`. Ends with the mixed write (no barrier).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_mixer(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        mw: &MixerW,
        n: u32,
        res: u64,
        pending: Option<Combine>,
        inj_out: u64,
    ) {
        let a = &pf.a;
        assert_eq!(mw.n_inj, 4);
        r.dispatch(
            &pf.pre,
            [4, n, 1],
            &PreArgs {
                res,
                outv: pending.map_or(0, |c| c.out),
                inj: pending.map_or(0, |c| c.inj),
                gamma: mw.norm,
                res_out: res,
                xn: a.xn16,
                scale: a.scale,
                xn32: if pf.exact { a.xn32 } else { 0 },
                xn_lo: if pf.gemm.split { a.xn16_lo } else { 0 },
                eps: self.eps,
                pad: 0,
            },
        );
        let down = Prod {
            role: "gemm_f16:hc_down",
            ty: mw.down_ty,
            w: mw.down,
            k: 8192,
            rows: 260,
            wt: a.wd,
            x16: a.xn16,
            x16_lo: a.xn16_lo,
            x32: a.xn32,
            xs: 8192,
            c: a.li,
            cs: LI,
        };
        let up = Prod {
            role: "gemm_f16:hc_up",
            ty: mw.up_ty,
            w: mw.up,
            k: 256,
            rows: 8192,
            wt: a.wu,
            x16: a.lo16,
            x16_lo: a.lo16_lo,
            x32: a.lo32,
            xs: 256,
            c: a.g,
            cs: 8192,
        };
        self.pf_dec(r, pf, &down);
        self.pf_dec(r, pf, &up);
        r.barrier();
        let segs = if pf.exact { 1 } else { DOWN_SEGS };
        if pf.exact {
            self.pf_mul(r, pf, &down, n);
        } else {
            pf.gemm.hi_only.set(single_role(down.role));
            pf.gemm.record_mul_seg(
                r,
                down.wt,
                down.rows,
                down.k,
                down.x16,
                down.x16_lo,
                n,
                down.c,
                down.cs,
                segs,
                li_seg(),
            );
            pf.gemm.hi_only.set(false);
            r.relabel(down.role);
        }
        r.barrier();
        r.dispatch(
            &pf.mid,
            [n, 1, 1],
            &MidArgs {
                li: a.li,
                lo: a.lo16,
                inj: inj_out,
                lo32: if pf.exact { a.lo32 } else { 0 },
                lo_lo: if pf.gemm.split { a.lo16_lo } else { 0 },
                stride: LI,
                nseg: segs,
                seg: li_seg(),
                pad: 0,
            },
        );
        r.barrier();
        if let Some((kern, [waves, tn, ti, xi])) = &pf.upmix {
            let n_pad = gemm::pad(n);
            let (el, tok) = (2048 / (16 * ti), n_pad / (16 * tn));
            r.dispatch(
                kern,
                if *xi != 0 {
                    [el.div_ceil(*waves), tok, 1]
                } else {
                    [tok.div_ceil(*waves), el, 1]
                },
                &UpMixArgs {
                    a: up.wt,
                    b: up.x16,
                    res,
                    scale: a.scale,
                    gamma: mw.norm,
                    mixed: a.mixed,
                    mixed16: a.mixed16,
                    n,
                    n_pad,
                },
            );
            return;
        }
        self.pf_mul(r, pf, &up, n);
        r.barrier();
        r.dispatch(
            &pf.post,
            [8, n, 1],
            &PostArgs {
                res,
                scale: a.scale,
                gamma: mw.norm,
                g: a.g,
                mixed: a.mixed,
                mixed16: a.mixed16,
                mixed_lo: if pf.gemm.split { a.mixed16_lo } else { 0 },
            },
        );
    }
}
