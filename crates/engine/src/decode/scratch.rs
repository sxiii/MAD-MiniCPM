//! Layout of the per-step scratch.

use super::*;

impl Scratch {
    /// Allocates the scratch of a step over `cols` columns (every buffer `cols` times its size, the
    /// columns back to back) through `a`. The MTP buffers are left at 0.
    pub(super) fn alloc(
        ctx: u32,
        cols: u64,
        a: &mut dyn FnMut(u64) -> Result<u64>,
    ) -> Result<Scratch> {
        let mut a = |n: u64| a(cols * n);
        let hb = HcFusedScratch::BYTES;
        let hcf = HcFusedScratch {
            part: a(hb[0])?,
            counter: a(hb[1])?,
            fin: a(hb[2])?,
        };
        let gb = GdnScratch::BYTES;
        let gdn = GdnScratch {
            qkvz: a(gb[0])?,
            ba: a(gb[1])?,
            qkv: a(gb[2])?,
            o: a(gb[3])?,
            y: a(gb[4])?,
        };
        let ab = AttnScratch::bytes(ctx);
        let attn = AttnScratch {
            qf: a(ab[0])?,
            kf: a(ab[1])?,
            vf: a(ab[2])?,
            ikf: a(ab[3])?,
            iqf: a(ab[4])?,
            q: a(ab[5])?,
            iq: a(ab[6])?,
            score: a(ab[7])?,
            sel: a(ab[8])?,
            part: a(ab[9])?,
            o: a(ab[10])?,
        };
        let mb = MoeScratch::BYTES;
        let moe = MoeScratch {
            logits: a(mb[0])?,
            ids: a(mb[1])?,
            wts: a(mb[2])?,
            g: a(mb[3])?,
            u: a(mb[4])?,
            h: a(mb[5])?,
            ys: a(mb[6])?,
            sg: a(mb[7])?,
            su: a(mb[8])?,
            sh: a(mb[9])?,
            sy: a(mb[10])?,
            sgate: a(mb[11])?,
        };
        Ok(Scratch {
            hcf,
            gdn,
            attn,
            moe,
            res: [a(8192 * 4)?, a(8192 * 4)?],
            mixed: a(2048 * 4)?,
            inj: [a(16)?, a(16)?],
            out: a(2048 * 4)?,
            ple: PleScratch {
                key: a(PleScratch::BYTES[0])?,
                value: a(PleScratch::BYTES[1])?,
            },
            logits: a(N_VOCAB as u64 * 4)?,
            cand: a(cand_bytes(N_VOCAB))?,
            m_res: [0, 0],
            m_cat: 0,
            hc: HcScratch {
                xn: a(HcScratch::BYTES[0])?,
                li: a(HcScratch::BYTES[1])?,
                lo: a(HcScratch::BYTES[2])?,
                g: a(HcScratch::BYTES[3])?,
            },
        })
    }
}
