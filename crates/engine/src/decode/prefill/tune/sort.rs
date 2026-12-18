//! Check both permutations, padding and the expert work list independently of GEMM.
use super::super::{SortArgs, max_items, max_pairs};
use gpu::{Gpu, Heap, Kernel, Staging};

pub(super) fn check(g: &Gpu, k: &Kernel) {
    let mut st = Staging::new(g, 1 << 20).unwrap();
    for tokens in [2, 6, 32, 126, 128, 130, 1024, 2048] {
        let pairs = max_pairs(tokens);
        let items = max_items(tokens);
        let slots = tokens * 8;
        let size = slots + pairs + items * 4;
        let ids = g.buffer(Heap::Device, 4 * slots as u64).unwrap();
        let out = g.buffer(Heap::Device, 4 * size as u64).unwrap();
        for experts in [1, 8, 251, 256] {
            let mut buckets = vec![vec![]; 256];
            let mut bytes = vec![];
            for s in 0..slots {
                let e = ((s * 73 + (s / 8) * 131) ^ (s >> 3)) % experts;
                buckets[e as usize].push(s);
                bytes.extend(e.to_le_bytes());
            }
            const SENTINEL: u32 = 0xabab_abab;
            let mut want = vec![SENTINEL; size as usize];
            want[slots as usize..(slots + pairs) as usize].fill(u32::MAX);
            let mut at = 0;
            let mut item = (slots + pairs) as usize;
            for (e, hits) in buckets.iter().enumerate() {
                let end = at + hits.len().next_multiple_of(16);
                for i in (at..end).step_by(128) {
                    want[item..item + 3].copy_from_slice(&[
                        e as u32,
                        i as u32,
                        (end - i).min(128) as u32,
                    ]);
                    item += 4;
                }
                for &s in hits {
                    want[s as usize] = at as u32;
                    want[slots as usize + at] = s;
                    at += 1;
                }
                at = end;
            }
            for i in (item + 2..want.len()).step_by(4) {
                want[i] = 0;
            }
            g.upload(&mut st, &ids, 0, &bytes).unwrap();
            g.once(|r| r.fill(&out, 0, size as u64 * 4, SENTINEL))
                .unwrap();
            g.once(|r| {
                r.dispatch(
                    k,
                    [1, 1, 1],
                    &SortArgs {
                        ids: ids.addr,
                        pair_of_slot: out.addr,
                        slot_of_pair: out.addr + 4 * slots as u64,
                        items: out.addr + 4 * (slots + pairs) as u64,
                        slots,
                        max_pairs: pairs,
                        max_items: items,
                        pad: 0,
                    },
                )
            })
            .unwrap();
            let mut got = vec![0; size as usize * 4];
            g.download(&out, 0, &mut got).unwrap();
            for (i, word) in got.chunks_exact(4).enumerate() {
                assert_eq!(
                    u32::from_le_bytes(word.try_into().unwrap()),
                    want[i],
                    "tokens={tokens} experts={experts} word={i}"
                );
            }
        }
        g.free(ids);
        g.free(out);
    }
    st.destroy(g);
}
