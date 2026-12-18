//! The hyper-connection mixer of the step, the windows and the MTP block: fused, or with `HC_PLAIN=1`
//! the unfused kernels (TODO K8).

use super::*;

impl<'g> Decoder<'g> {
    /// Records one mixer over `cols` columns as [`HcFused::record_cols`] does: `res_out` = `res_in` with
    /// `comb` folded in, `mixed` and (if the mixer has inject rows) `inj_out` from `res_out`. `window`:
    /// the addresses lie in the window scratch (else in the step scratch, `cols` = 1). Ends with the
    /// writes of `mixed`; the caller places the barrier before consumers.
    ///
    /// With [`crate::hc::HcShape::plain`] the same through the unfused kernels: a copy of the residual,
    /// the combine in place on the copy, then norm, down, act, up and mix per column on its own scratch.
    /// Every column gets the single-column arithmetic, so windows and steps still agree bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_mixer(
        &self,
        r: &mut Recorder<'g>,
        window: bool,
        mw: &MixerW,
        res_in: u64,
        comb: Option<Combine>,
        res_out: u64,
        mixed: u64,
        inj_out: u64,
        cols: u32,
    ) {
        let k = &self.k;
        let (s, buf) = if window {
            (&self.ws, &self.wscratch.buffer)
        } else {
            assert_eq!(cols, 1, "the step scratch holds one column");
            (&self.s, &self.scratch.buffer)
        };
        if !k.hcf.shape.plain {
            k.hcf.record_cols(
                r, mw, &s.hcf, self.eps, res_in, comb, res_out, mixed, inj_out, cols,
            );
            return;
        }
        assert!(res_out != res_in);
        let cols = cols as u64;
        r.copy(
            buf,
            res_in - buf.addr,
            buf,
            res_out - buf.addr,
            cols * 8192 * 4,
        );
        r.barrier();
        if let Some(c) = comb {
            for col in 0..cols {
                k.hc.record_combine(
                    r,
                    res_out + col * 8192 * 4,
                    c.out + col * 2048 * 4,
                    c.inj + col * 16,
                );
            }
            r.barrier();
        }
        let hb = HcScratch::BYTES;
        for col in 0..cols {
            let sc = HcScratch {
                xn: s.hc.xn + col * hb[0],
                li: s.hc.li + col * hb[1],
                lo: s.hc.lo + col * hb[2],
                g: s.hc.g + col * hb[3],
            };
            k.hc.record_mix(
                r,
                &k.mv,
                mw,
                &sc,
                self.eps,
                res_out + col * 8192 * 4,
                mixed + col * 2048 * 4,
                inj_out + col * 16,
            );
        }
    }
}
