//! The tower as a list of dispatches (see the module comment of `vit` for the order).

use super::*;
use gpu::{Args, Recorder};

macro_rules! args {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct $name { $($f: $t),* }
        unsafe impl Args for $name {}
    };
}
args!(UnfoldArgs {
    px: u64,
    dst: u64,
    n: u32,
    n_pad: u32,
    pw: u32,
    w: u32,
    px1: u64,
    kg: u32,
    pad: u32
});
args!(AddArgs {
    c: u64,
    add: u64,
    dst: u64,
    width: u32,
    c_stride: u32,
    n: u32,
    per_token: u32
});
args!(LnArgs {
    x: u64,
    c: u64,
    bias: u64,
    gamma: u64,
    beta: u64,
    dst: u64,
    n: u32,
    c_stride: u32,
    eps: f32
});
args!(GeluArgs {
    c: u64,
    bias: u64,
    dst: u64,
    n: u32,
    n_pad: u32,
    kg: u32,
    c_stride: u32
});
args!(QkvArgs {
    c: u64,
    bias: u64,
    rope: u64,
    dst: u64,
    n: u32,
    n_pad: u32,
    scale: f32
});
args!(AttnArgs {
    qkv: u64,
    o: u64,
    n: u32,
    n_pad: u32,
    head0: u32,
    pad: u32
});

impl Vit {
    /// One matrix product: tiles of matrix `mi` × the packed activations at `t` → `c`.
    fn mul(&self, r: &mut Recorder<'_>, work: &Buffer, mi: usize, n: u32, c_stride: u32) {
        let m = self.tiles.mats[mi];
        let a = match (self.home, &self.card, self.card_off[mi]) {
            (Home::Device, ..) => self.wbuf.addr + m.off,
            (Home::Stream, Some(card), Some(at)) => card.addr + at,
            (Home::Stream, ..) => {
                r.copy(&self.wbuf, m.off, work, self.lay.wt, m.bytes());
                self.wa + self.lay.wt
            }
        };
        r.barrier();
        let (t, c) = (self.wa + self.lay.t, self.wa + self.lay.c);
        self.gemm
            .record_mul(r, a, m.rows, m.k, t, 0, n, c, c_stride);
        r.barrier();
    }

    #[allow(clippy::too_many_arguments)]
    fn ln(
        &self,
        r: &mut Recorder<'_>,
        merge: bool,
        n: u32,
        c: Option<(u32, u32)>,
        gamma: u32,
        beta: u32,
    ) {
        let (wa, pa) = (self.wa, self.pbuf.addr);
        let groups = if merge { 4 * pad(n / 4) } else { pad(n) };
        let (c_addr, bias) = match c {
            Some((bias, _)) => (wa + self.lay.c, pa + bias as u64 * 4),
            None => (0, 0),
        };
        r.dispatch(
            if merge { &self.k.ln_merge } else { &self.k.ln },
            [groups, 1, 1],
            &LnArgs {
                x: wa + self.lay.x,
                c: c_addr,
                bias,
                gamma: pa + gamma as u64 * 4,
                beta: pa + beta as u64 * 4,
                dst: wa + self.lay.t,
                n,
                c_stride: c.map_or(0, |c| c.1),
                eps: self.cfg.eps,
            },
        );
    }

    fn gelu(&self, r: &mut Recorder<'_>, n: u32, bias: u32, k: u32, c_stride: u32) {
        let np = pad(n);
        r.dispatch(
            &self.k.gelu,
            [(np * (k / 16)).div_ceil(256), 1, 1],
            &GeluArgs {
                c: self.wa + self.lay.c,
                bias: self.pbuf.addr + bias as u64 * 4,
                dst: self.wa + self.lay.t,
                n,
                n_pad: np,
                kg: k / 16,
                c_stride,
            },
        );
    }

    /// Appends the whole tower for an image of `n` patches, `pw` per row, staged in `io`; `pair`: a
    /// frame pair of a video, the second frame staged behind the first.
    pub(super) fn record(&self, r: &mut Recorder<'_>, n: u32, pw: u32, work: &Buffer, pair: bool) {
        let (wa, pa, ia) = (self.wa, self.pbuf.addr, self.io.addr);
        let l = &self.lay;
        let np = pad(n);
        let p = |off: u32| pa + off as u64 * 4;
        let kg = if pair { 96 } else { 48 };
        // patch embedding + bias + positions
        r.dispatch(
            &self.k.unfold,
            [np * kg / 256, 1, 1],
            &UnfoldArgs {
                px: ia + l.px,
                dst: wa + l.t,
                n,
                n_pad: np,
                pw,
                w: pw * 16,
                px1: ia + l.px + l.px_frame,
                kg,
                pad: 0,
            },
        );
        self.mul(r, work, if pair { self.tiles.pair } else { 0 }, n, W);
        r.dispatch(
            &self.k.add,
            [(n * W).div_ceil(256), 1, 1],
            &AddArgs {
                c: wa + l.c,
                add: ia + l.add,
                dst: wa + l.x,
                width: W,
                c_stride: W,
                n,
                per_token: 1,
            },
        );
        r.barrier();
        let mut pending: Option<(u32, u32)> = None; // (bias, c_stride) of the GEMM output not yet added to x
        for il in 0..self.cfg.layers {
            let [ln1w, ln1b, qkvb, outb, ln2w, ln2b, upb, downb] = self.par.blk[il];
            let mi = 1 + 4 * il;
            self.ln(r, false, n, pending, ln1w, ln1b);
            self.mul(r, work, mi, n, 3 * W);
            r.dispatch(
                &self.k.qkv,
                [np, 1, 1],
                &QkvArgs {
                    c: wa + l.c,
                    bias: p(qkvb),
                    rope: ia + l.rope,
                    dst: wa + l.qkv,
                    n,
                    n_pad: np,
                    scale: 1.0 / (self.cfg.head_dim as f32).sqrt(),
                },
            );
            r.barrier();
            // all heads in one dispatch unless an experiment asks for fewer (TODO V10: fewer are slower)
            let heads = self.cfg.heads as u32;
            for head0 in (0..heads).step_by(self.attn_heads as usize) {
                r.dispatch(
                    &self.k.attn,
                    [np / 32, self.attn_heads.min(heads - head0), 1],
                    &AttnArgs {
                        qkv: wa + l.qkv,
                        o: wa + l.o,
                        n,
                        n_pad: np,
                        head0,
                        pad: 0,
                    },
                );
                r.barrier();
            }
            self.gemm.record_pack(r, wa + l.o, W, W, n, wa + l.t, 0);
            self.mul(r, work, mi + 1, n, W);
            self.ln(r, false, n, Some((outb, W)), ln2w, ln2b);
            self.mul(r, work, mi + 2, n, pad(FF));
            self.gelu(r, n, upb, FF, pad(FF));
            self.mul(r, work, mi + 3, n, W);
            pending = Some((downb, W));
        }
        // post LayerNorm into the merger's input, then mm.0 → GELU → mm.2 → + bias
        let (nt, mi) = (n / 4, 1 + 4 * self.cfg.layers);
        self.ln(r, true, n, pending, self.par.post_w, self.par.post_b);
        self.mul(r, work, mi, nt, 4 * W);
        self.gelu(r, nt, self.par.mm0_b, 4 * W, 4 * W);
        self.mul(r, work, mi + 1, nt, self.cfg.proj as u32);
        let proj = self.cfg.proj as u32;
        r.dispatch(
            &self.k.add,
            [(nt * proj).div_ceil(256), 1, 1],
            &AddArgs {
                c: wa + l.c,
                add: p(self.par.mm2_b),
                dst: ia + l.emb,
                width: proj,
                c_stride: proj,
                n: nt,
                per_token: 0,
            },
        );
        r.barrier_host();
    }
}
