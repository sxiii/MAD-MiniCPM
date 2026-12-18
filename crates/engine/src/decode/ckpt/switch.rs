//! HS2. Isolate copying from prompt processing, then include restore and ring refill.
use super::*;
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn roofs(g: &Gpu, n: usize) {
    g.check_budget(Heap::Host, 3 * n as u64, HOST_KEEP).unwrap();
    let src = vec![0x51u8; n];
    let mut dst = vec![0x42u8; n];
    let dev = g.buffer(Heap::Device, n as u64).unwrap();
    let mut st = gpu::Staging::new(g, 64 << 20).unwrap();
    for round in 0..4 {
        let t = Instant::now();
        dst.copy_from_slice(std::hint::black_box(&src));
        std::hint::black_box(&dst);
        let host = ms(t);
        let t = Instant::now();
        std::thread::scope(|s| {
            let chunk = n.div_ceil(4);
            for (d, a) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
                s.spawn(move || d.copy_from_slice(a));
            }
        });
        std::hint::black_box(&dst);
        let four = ms(t);
        let t = Instant::now();
        st.upload(g, &dev, 0, &src).unwrap();
        st.flush(g).unwrap();
        let up = ms(t);
        dst.fill(0);
        let t = Instant::now();
        g.download(&dev, 0, &mut dst).unwrap();
        let down = ms(t);
        assert!(src == dst);
        println!("ROOF {n} {round} {host:.3} {four:.3} {up:.3} {down:.3}");
    }
    st.destroy(g);
    g.free(dev);
}

// Both sequences have a fully mirrored history. Seed each plane and pooled key
// range with a distinct word. The first refill must overwrite the other ring.
fn seed(d: &mut Decoder, len: u32, tag: u32) {
    d.reset().unwrap();
    let c = d.cache_layout();
    let cells = u64::from(len) * AttnCache::cell_bytes(true);
    d.gpu
        .once(|r| {
            for (i, (host, card)) in d.hosts.iter().zip(&d.caches).enumerate() {
                let v = tag + 4 * i as u32;
                r.fill(host, c.hk(), cells, v);
                r.fill(host, c.hv(), cells, v + 1);
                r.fill(card, c.pooled(), u64::from(len) * 64, v + 2);
            }
        })
        .unwrap();
    d.tier_replaced(len);
    refill(d, len);
    d.h_src = HSrc::Lost;
    d.checkpoint(len, None).unwrap();
}

fn refill(d: &mut Decoder, len: u32) {
    for group in [tier::TRUNK, tier::MTP] {
        d.tier_before(group, len, 1).unwrap();
    }
}

fn verify(p: &mut Parked, tag: u32) {
    use std::hash::Hasher;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    let cells = p.len as usize * AttnCache::cell_bytes(true) as usize;
    for (i, kv) in p.kv.iter_mut().enumerate() {
        let v = tag + 4 * i as u32;
        // SAFETY: the park has completed and the caller owns the parked buffers.
        let buf = unsafe { kv.bytes_mut() };
        let (k, val, pooled) = if p.handed {
            // SAFETY: the parked history is idle and has not been donated.
            let host = unsafe { p.host[i].bytes_mut() };
            let (k, val) = host.split_at(host.len() / 2);
            (&k[..cells], &val[..cells], &buf[..])
        } else {
            (&buf[..cells], &buf[cells..2 * cells], &buf[2 * cells..])
        };
        for (part, word) in [(k, v), (val, v + 1), (pooled, v + 2)] {
            assert!(
                part.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|w| *w == word.to_ne_bytes())
            );
            hash.write(part);
        }
    }
    println!("CHECK {} {tag} {:016x}", p.len, hash.finish());
}

fn switches(d: &mut Decoder, len: u32) {
    seed(d, len, 100);
    let t = Instant::now();
    let mut next = d.park(len).unwrap();
    println!(
        "FIRST {len} {:.3} spare_mib={}",
        ms(t),
        d.host_spare_bytes() >> 20
    );
    verify(&mut next, 100);
    seed(d, len, 200);
    for round in 0..8 {
        let start = Instant::now();
        let mut parked = d.park_for(len, Some(&mut next)).unwrap();
        let park = ms(start);
        assert_eq!(d.packed_prefix, 0);
        let t = Instant::now();
        d.unpark(next).unwrap();
        let unpark = ms(t);
        let t = Instant::now();
        d.restore(len).unwrap();
        let restore = ms(t);
        let t = Instant::now();
        refill(d, len);
        if !d.parks_handed(len) {
            assert_eq!(d.packed_prefix, len);
        }
        let fill = ms(t);
        let total = ms(start);
        println!(
            "SWITCH {len} {round} {} {park:.3} {unpark:.3} {restore:.3} {fill:.3} {total:.3}",
            d.park_payload(len)
        );
        if round >= 6 {
            verify(&mut parked, if round == 6 { 200 } else { 100 });
        }
        next = parked;
    }
    d.unpark_drop(next);
    if !d.parks_handed(len) {
        let m = d.host_cache_memory();
        let packed = d.park_payload(len);
        assert_eq!(m.spare_kv_bytes, packed);
        // A smaller cap must release the idle set without losing a checkpoint.
        let before = d.checkpoints();
        d.set_host_cache_budget(Some(m.total_bytes - packed))
            .unwrap();
        assert_eq!(d.host_cache_memory().total_bytes, m.total_bytes - packed);
        assert_eq!(d.checkpoints(), before);
        d.set_host_cache_budget(m.budget_bytes).unwrap();
    }
}

// Exercise the split between an unchanged prefix and a dirty suffix,
// including a draft write made while taking the end checkpoint.
fn partial_rewrite(d: &mut Decoder, grow: u32) {
    let len = 4096;
    let old = len - grow;
    seed(d, old, 100);
    let p = d.park(old).unwrap();
    let first = p.kv[0].addr;
    d.unpark(p).unwrap();
    d.restore(old).unwrap();
    let cut = old - 3;
    let cell = AttnCache::cell_bytes(true);
    let c = d.cache_layout();
    let mut p = d
        .park_with(len, None, false, |dec| {
            dec.tier_before(tier::MTP, cut, len - cut)?;
            assert_eq!(dec.packed_prefix, cut);
            let last = dec.caches.last().unwrap();
            dec.gpu.once(|r| {
                for offset in [c.k(), c.v()] {
                    r.fill(
                        last,
                        offset + u64::from(cut) * cell,
                        u64::from(len - cut) * cell,
                        999,
                    );
                }
            })
        })
        .unwrap();
    assert_eq!(p.kv[0].addr, first);
    let i = p.kv.len() - 1;
    // SAFETY: the park has completed and the test owns the payload.
    let kv = unsafe { p.kv[i].bytes_mut() };
    for (plane, offset) in [0, u64::from(len) * cell].into_iter().enumerate() {
        for t in [cut - 1, cut, len - 1] {
            let at = (offset + u64::from(t) * cell) as usize;
            let expected = if t < cut {
                100 + 4 * i as u32 + plane as u32
            } else {
                999
            };
            assert_eq!(kv[at..at + 4], expected.to_ne_bytes());
        }
    }
    d.unpark_drop(p);
}

#[test]
#[ignore = "HS2, needs the GPU and model"]
fn park_switch() {
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    assert_eq!(d.kv_hot(), Some(106496));
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    if std::env::var_os("HS2_SPARE").is_some() {
        let t = Instant::now();
        let size = AttnCache::host_bytes(d.ctx, true);
        d.cache_room(size * d.hosts.len() as u64, HOST_KEEP, false)
            .unwrap();
        for _ in 0..d.hosts.len() {
            let b = d.cache_buffer(size).unwrap();
            d.host_spare.push(b);
        }
        let alloc = ms(t);
        // SAFETY: fresh buffers, never submitted. Join before any decoder work.
        let spare: Vec<_> = d
            .host_spare
            .iter_mut()
            .map(|b| unsafe { b.bytes_mut() })
            .collect();
        std::thread::scope(|s| {
            s.spawn(|| {
                let locked = w.model.lock(&w.ple_table.t).is_ok();
                let t = Instant::now();
                for plane in spare {
                    for page in plane.chunks_mut(4096) {
                        page[0] = 0;
                    }
                }
                println!(
                    "SPARE alloc_ms={alloc:.3} touch_ms={:.3} locked={locked}",
                    ms(t)
                );
                if locked {
                    w.model.unlock(&w.ple_table.t).unwrap();
                }
            });
        });
    }
    for len in [32768, 65536, 102400, 131072] {
        if std::env::var_os("HS2_ROOF").is_some() {
            roofs(&g, d.park_payload(len) as usize);
        }
        switches(&mut d, len);
    }
    partial_rewrite(&mut d, 0);
    partial_rewrite(&mut d, 128);
    println!("CACHE peak_mib={}", d.host_cache_memory().peak_bytes >> 20);
    d.destroy();
    dw.free(&g);
}

/// Alternate two real 64K histories. Include the first draft and step in
/// the switch time. Readbacks and full payload checks are outside the timer.
#[test]
#[ignore = "HS2, needs the GPU, model and long250k"]
fn two_histories() {
    use std::hash::{Hash, Hasher};
    const N: usize = 65536;
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(&gguf::locate::prompt("long250k"), true);
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    assert_eq!(d.kv_hot(), Some(106496));
    let feed = |d: &mut Decoder, offset: usize| {
        d.reset().unwrap();
        let seq = &ids[offset..offset + N + 1];
        let rows = model::ple::rows_for_sequence(&w.cfg, seq);
        let chunk = pf_max() as usize;
        for pos in (0..N).step_by(chunk) {
            let end = (pos + chunk).min(N);
            let pl: Vec<f32> = rows[pos..end]
                .iter()
                .flat_map(|r| model::ple::embedding(&w, r))
                .collect();
            d.prefill(&seq[pos..end], pos as u32, &pl, true).unwrap();
        }
        d.checkpoint(N as u32, None).unwrap();
        (seq[N], model::ple::embedding(&w, &rows[N]).to_vec())
    };
    let step = |d: &mut Decoder, (token, pl): &(u32, Vec<f32>)| {
        d.draft(*token, N as u32, 2).unwrap();
        let drafts = [0, 1].map(|i| {
            let p = d.draft_out(i);
            (p.token, p.margin.to_bits())
        });
        d.step(*token, N as u32, pl, &SampleParams::greedy())
            .unwrap();
        drafts
    };
    let read = |d: &Decoder| {
        d.logits()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let checksum = |p: &mut Parked| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        // SAFETY: all GPU commands using these owned buffers have completed.
        for b in &mut p.kv {
            h.write(unsafe { b.bytes_mut() });
        }
        h.finish()
    };
    let a = feed(&mut d, 0);
    let want_a = (step(&mut d, &a), read(&d));
    let mut next = d.park(N as u32).unwrap();
    let mut hashes = [Some(checksum(&mut next)), None];
    let b = feed(&mut d, N + 1);
    let want_b = (step(&mut d, &b), read(&d));
    let inputs = [a, b];
    let wants = [want_a, want_b];
    let mut h = std::collections::hash_map::DefaultHasher::new();
    wants.hash(&mut h);
    println!("OUTPUT {:016x}", h.finish());
    for i in 0..10 {
        let seat = i % 2;
        let t = Instant::now();
        let mut parked = d.park_for(N as u32, Some(&mut next)).unwrap();
        let park = ms(t);
        d.unpark(next).unwrap();
        d.restore(N as u32).unwrap();
        let restored = ms(t);
        let drafts = step(&mut d, &inputs[seat]);
        let total = ms(t);
        assert_eq!(drafts, wants[seat].0);
        assert!(read(&d) == wants[seat].1);
        println!("REAL {i} {park:.3} {restored:.3} {total:.3}");
        if i == 0 || i >= 8 {
            let got = checksum(&mut parked);
            assert_eq!(got, *hashes[1 - seat].get_or_insert(got));
            println!("PAYLOAD {} {got:016x}", 1 - seat);
        }
        next = parked;
    }
    d.unpark_drop(next);
    let m = d.host_cache_memory();
    assert_eq!(m.spare_kv_bytes, d.park_payload(N as u32));
    println!(
        "CACHE total={} peak={} spare={}",
        m.total_bytes, m.peak_bytes, m.spare_kv_bytes
    );
    // Reserve room for another full copy at the current cap. Only
    // the idle packed buffers should be reclaimed.
    d.set_host_cache_budget(Some(m.total_bytes)).unwrap();
    d.cache_room(m.spare_kv_bytes, HOST_KEEP, false).unwrap();
    let after = d.host_cache_memory();
    assert_eq!(after.spare_kv_bytes, 0);
    assert_eq!(d.packed_prefix, 0);
    assert_eq!(after.total_bytes + m.spare_kv_bytes, m.total_bytes);
    assert_eq!(after.reclaimed_bytes, m.reclaimed_bytes + m.spare_kv_bytes);
    d.destroy();
    dw.free(&g);
}
