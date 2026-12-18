//! MTP context of a chunk.

use super::*;

impl<'g> Decoder<'g> {
    /// MTP cache cells of a chunk (research/01 §9.1): the cell of token t is built from its embedding and
    /// the trunk's hidden row of the position before it (`hc` for t = 0, else `h[t - 1]`): input norms →
    /// eh_proj → mixer → k / v / raw indexer key into the MTP block's own cache. Nothing is drafted.
    pub(super) fn pf_mtp(&self, r: &mut Recorder<'g>, pf: &Prefill, n: u32, nr: u32, h: u64) {
        // Keep the draft-cache pass at serving precision while tuning trunk products.
        let correction = pf.gemm.correction.replace(gemm::Correction::Both);
        let tile = if pf.mtp_in_batch.is_some() && !pf.exact {
            MTP_TILE
        } else {
            n
        };
        for offset in (0..nr).step_by(tile as usize) {
            if offset > 0 {
                r.barrier();
            }
            let real = tile.min(nr - offset);
            self.pf_mtp_tile(r, pf, real.next_multiple_of(att_round()), real, h, offset);
        }
        pf.gemm.correction.set(correction);
    }

    fn pf_mtp_tile(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        n: u32,
        nr: u32,
        trunk: u64,
        offset: u32,
    ) {
        let (a, m) = (&pf.a, &self.mtp);
        let batch = pf.mtp_in_batch.as_ref().filter(|_| !pf.exact);
        let (s, bytes) = mtp_s(a.fam, pf_max() as u64, pf.mtp_in_batch.is_some());
        assert!(bytes <= a.fam_bytes);
        let g = &pf.gemm;
        let h = trunk + u64::from(offset) * 8192 * 4;
        let first_h = if offset == 0 { a.hc } else { h - 8192 * 4 };
        let tok = pf.pstep.addr + 4 + 4 * u64::from(offset);
        if let Some(kernel) = batch {
            r.dispatch(
                kernel,
                [4, n, 1],
                &MtpInArgs {
                    tok,
                    emb: self.ple.emb,
                    enorm: m.enorm,
                    hnorm: m.hnorm,
                    h,
                    cat: s.cat16,
                    eps: self.eps,
                    pad: 0,
                    first_h,
                    cat_lo: if g.split { s.cat16_lo } else { 0 },
                },
            );
            if pf.img_on {
                r.barrier();
                let lo = if g.split { s.cat16_lo } else { 0 };
                let img = pf.img.as_ref().unwrap();
                img.record_mtp(r, n, offset, m.enorm, s.cat16, lo, self.eps, false);
            }
        } else {
            for t in 0..u64::from(n) {
                r.dispatch(
                    &self.k.mtp_in,
                    [4, 1, 1],
                    &MtpInArgs {
                        tok: tok + 4 * t,
                        emb: self.ple.emb,
                        enorm: m.enorm,
                        hnorm: m.hnorm,
                        h: if t == 0 {
                            first_h
                        } else {
                            h + (t - 1) * 8192 * 4
                        },
                        cat: s.cat + t * 4 * 4096 * 4,
                        eps: self.eps,
                        pad: 0,
                        first_h: 0,
                        cat_lo: 0,
                    },
                );
            }
            if let Some(img) = pf.img.as_ref().filter(|_| pf.img_on) {
                r.barrier();
                img.record_mtp(r, n, offset, m.enorm, s.cat, 0, self.eps, true);
            }
        }
        let eh = Prod {
            role: "gemm_f16:mtp_eh",
            ty: m.eh_ty,
            w: m.eh,
            k: 4096,
            rows: 2048,
            wt: a.wbig,
            x16: s.cat16,
            x16_lo: s.cat16_lo,
            x32: s.cat,
            xs: 4096,
            c: s.mres,
            cs: 2048,
        };
        self.pf_dec(r, pf, &eh);
        r.barrier();
        if batch.is_none() && !pf.exact {
            g.record_pack(r, s.cat, 4096, 4096, 4 * n, s.cat16, s.cat16_lo);
            r.barrier();
        }
        // one product per (token, stream): the output is the block's residual [n][4 × 2048]
        self.pf_mul(r, pf, &eh, 4 * n);
        r.barrier();
        self.pf_mixer(r, pf, &m.hc_attn, n, s.mres, None, a.inj[0]);
        let w = &m.attn;
        let mut wb = Bump(a.wbig);
        let mats = [
            (&w.k, 512u32, s.kf, "gemm_f16:mtp_k"),
            (&w.v, 512, s.vf, "gemm_f16:mtp_v"),
            (&w.ik, 128, s.ikf, "gemm_f16:mtp_ik"),
        ];
        let prods: Vec<Prod> = mats
            .iter()
            .map(|mt| Prod {
                role: mt.3,
                ty: mt.0.ty,
                w: mt.0.addr,
                k: 2048,
                rows: mt.1,
                wt: wb.take(g.w_scratch(mt.1, 2048)),
                x16: a.mixed16,
                x16_lo: a.mixed16_lo,
                x32: a.mixed,
                xs: 2048,
                c: mt.2,
                cs: mt.1,
            })
            .collect();
        for p in &prods {
            self.pf_dec(r, pf, p);
        }
        r.barrier();
        for p in &prods {
            self.pf_mul(r, pf, p, n);
        }
        r.barrier();
        // prep writes the cells; its query outputs are not needed (no projections for them: it reads
        // finite scratch and writes scratch)
        r.dispatch(
            self.k.attn.prep_k(m.cache.q8),
            [23, nr, 1],
            &PrepArgs {
                step: pf.pstep.addr + PS_ROUND + 16 * u64::from(offset / att_round()),
                qf: s.mres,
                kf: s.kf,
                vf: s.vf,
                ikf: s.ikf,
                iqf: s.mres,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: w.iq_norm,
                ikn: w.ik_norm,
                q: s.q,
                iq: s.iq,
                kc: m.cache.k(),
                vc: m.cache.v(),
                ring: m.cache.ring(),
                pooled: m.cache.pooled(),
                eps: self.eps,
                rope_scale: self.rope_base.powf(-2.0 / 64.0),
                mpos: self.k.attn.mpos,
            },
        );
    }
}
