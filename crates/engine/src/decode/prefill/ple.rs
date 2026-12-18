//! PLE injection of a chunk.

use super::*;

impl<'g> Decoder<'g> {
    /// PLE injection of a chunk at the top of layer 1, in place on `res`; the conv history advances.
    pub(super) fn pf_ple(&self, r: &mut Recorder<'g>, pf: &Prefill, res: u64, n: u32, nr: u32) {
        let a = &pf.a;
        let (s, bytes) = ple_s(a.fam, pf_max() as u64);
        assert!(bytes <= a.fam_bytes);
        let (g, w) = (&pf.gemm, &self.ple);
        let w_val = a.wbig + pf.gemm.w_scratch(8192, 2048);
        let sc = &self.scratch.buffer;
        g.record_pack(r, pf.ple_emb.addr, 2048, 2048, n, a.mixed16, a.mixed16_lo);
        let emb = |role, ty, wa, rows, wt, c| Prod {
            role,
            ty,
            w: wa,
            k: 2048,
            rows,
            wt,
            x16: a.mixed16,
            x16_lo: a.mixed16_lo,
            x32: pf.ple_emb.addr,
            xs: 2048,
            c,
            cs: rows,
        };
        let key = emb("gemm_f16:ple_key", w.key_ty, w.key, 8192, a.wbig, s.key);
        let value = emb(
            "gemm_f16:ple_val",
            w.value_ty,
            w.value,
            2048,
            w_val,
            s.value,
        );
        self.pf_dec(r, pf, &key);
        self.pf_dec(r, pf, &value);
        r.copy(
            sc,
            self.ple_win - sc.addr,
            &pf.buf,
            s.xs - pf.buf.addr,
            WIN_BYTES,
        );
        r.barrier();
        self.pf_mul(r, pf, &key, n);
        self.pf_mul(r, pf, &value, n);
        r.barrier();
        r.dispatch(
            &pf.ple_mix,
            [4, n, 1],
            &PleMixArgs {
                key: s.key,
                value: s.value,
                res,
                nk: w.nk,
                nq: w.nq,
                nc: w.nc,
                vs: s.vs,
                xs: s.xs,
                eps: self.eps,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &pf.ple_conv,
            [32, n, 1],
            &PleConvArgs {
                xs: s.xs,
                vs: s.vs,
                cw: w.conv,
                res,
            },
        );
        // history = the last 9 conv inputs of [history | real tokens of the chunk]
        r.copy(
            &pf.buf,
            s.xs + nr as u64 * 8192 * 4 - pf.buf.addr,
            sc,
            self.ple_win - sc.addr,
            WIN_BYTES,
        );
    }
}
