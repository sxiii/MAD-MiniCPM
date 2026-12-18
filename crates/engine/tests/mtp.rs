//! MTP block on the GPU (TODO 6.1) vs the CPU oracle (Act::F32, F16 KV):
//! 1. catch-up over a prompt: position p gets (token p, target h_nextn of p - 1; zeros at 0);
//!    logits and h_out compared per position;
//! 2. draft chain from the last prompt token: tok = id_last, h = h_nextn of the last position, then each
//!    step feeds its own greedy pick and h_out (depth 3), drafts compared with the oracle's chain.
//!
//! `cargo test -p engine --release --test mtp -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::weights::load;
use gpu::Gpu;
use reference::{KvFmt, Logits, MtpState, Opts, Reference, State, Trace, ops::Act};

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-300)).sqrt()
}
fn argmax(v: &[f32]) -> usize {
    let mut m = 0;
    for i in 1..v.len() {
        if v[i] > v[m] {
            m = i;
        }
    }
    m
}

#[test]
#[ignore = "needs the GPU"]
fn mtp_vs_reference() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(
        "fn main() {\n    let v: Vec<u32> = (0..10).collect();\n    for x in &v {\n        println!(\"{}\", x);\n    }\n}\n",
        true,
    );
    let n = ids.len();
    let (v, e) = (w.cfg.vocab, 8192);
    let r = Reference::new(
        &w,
        Opts {
            act: Act::F32,
            kv: KvFmt::F16,
        },
    );
    let out = r.forward(&mut State::new(&w), &ids, Logits::Last, &mut Trace::off());
    let id_last = argmax(&out.logits) as u32;
    let mut hin = vec![0f32; n * e];
    hin[e..].copy_from_slice(&out.h_nextn[..(n - 1) * e]);
    let mut ms = MtpState::default();
    let mo = r.forward_mtp(&mut ms, &ids, &hin, Logits::All, &mut Trace::off());
    // oracle draft chain (depth 3)
    let mut want = Vec::new();
    let (mut t, mut h) = (id_last, out.h_nextn[(n - 1) * e..].to_vec());
    let mut want_h = Vec::new();
    for _ in 0..3 {
        let o = r.forward_mtp(&mut ms, &[t], &h, Logits::Last, &mut Trace::off());
        t = argmax(&o.logits) as u32;
        h = o.h_nextn;
        want.push(t);
        want_h.push(h.clone());
    }

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        65536,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let (mut wl, mut wh, mut same) = (0f64, 0f64, 0);
    for p in 0..n {
        let (so, lg, ho) = dec
            .mtp_debug(ids[p], p as u32, &hin[p * e..(p + 1) * e])
            .unwrap();
        let lc = &mo.logits[p * v..(p + 1) * v];
        wl = wl.max(rel_l2(&lg, lc));
        wh = wh.max(rel_l2(&ho, &mo.h_nextn[p * e..(p + 1) * e]));
        same += (so.token as usize == argmax(lc)) as usize;
    }
    println!(
        "catch-up: {n} positions, greedy pick equal {same}/{n}; worst rel-L2 logits {wl:.1e}, h_out {wh:.1e}"
    );
    let mut got = Vec::new();
    let (mut t, mut h) = (id_last, out.h_nextn[(n - 1) * e..].to_vec());
    let mut wdh = 0f64;
    for i in 0..3 {
        let (so, _, ho) = dec.mtp_debug(t, (n + i) as u32, &h).unwrap();
        t = so.token;
        wdh = wdh.max(rel_l2(&ho, &want_h[i]));
        h = ho;
        got.push(t);
    }
    println!(
        "drafts after id_last {id_last}: GPU {got:?}, oracle {want:?}; worst h_out rel-L2 {wdh:.1e}"
    );
    dec.destroy();
    dw.free(&g);
    assert_eq!(same, n);
    assert_eq!(got, want);
    assert!(wl < 1e-3 && wh < 1e-3);
}

/// TODO Q3: MTP cache cells written by the append-only recording equal those of the whole attention, bit
/// for bit — over a generation at depth 2 with forced rejections (catch-up cells after windows of every
/// acceptance), across many 4-token pooling boundaries. Compares the MTP cache's K / V cells, pooled
/// indexer keys and raw-key ring, the tokens and the drafts of every round.
/// `cargo test -p engine --release --test mtp cache_append_equals_full -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn cache_append_equals_full() {
    use engine::attn::AttnCache;
    use engine::sample::SampleParams;
    use engine::spec::{Config, Depth, generate};
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("copy");
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(301).collect();
    let eog = [tok.token_id("<|im_end|>").unwrap()];
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    const CTX: u32 = 65536;
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let n = 96;
    let run = |dec: &mut Decoder, full: bool| {
        dec.set_mtp_full_cell(full);
        dec.reset().unwrap();
        // every third round loses one draft, cycling through the draft positions
        let mut spoil = |r: usize, d: &mut Vec<u32>| {
            if r % 3 == 1 && !d.is_empty() {
                let i = (r / 3) % d.len();
                d[i] = (d[i] + 1) % 1000;
            }
        };
        let out = generate(
            &w,
            dec,
            &ids,
            None,
            Config {
                n,
                depth: Depth::Fixed(2),
                suffix: None,
                images: &[],
                params: SampleParams::greedy(),
                eog: &eog,
                tamper: Some(&mut spoil),
                first_logits: false,
                prompt_window: true,
                prefill: false,
                ckpt_every: 0,
                ckpt_gen: 0,
                park: 0,
                on_tokens: None,
                cancel: None,
                round_log: false,
            },
        )
        .unwrap();
        // the cells of every position the sequence reached, the pooled keys of its closed blocks, the ring
        let len = (ids.len() + out.tokens.len() - 1) as u64;
        let c = AttnCache::plain(CTX, 0, dec.kv_q8);
        let cell = AttnCache::cell_bytes(dec.kv_q8);
        let mut bytes = dec.cache_read(10, c.k(), (len * cell) as usize).unwrap();
        bytes.extend(dec.cache_read(10, c.v(), (len * cell) as usize).unwrap());
        bytes.extend(
            dec.cache_read(10, c.pooled(), (len / 4 * 256) as usize)
                .unwrap(),
        );
        bytes.extend(dec.cache_read(10, c.ring(), 8 * 256).unwrap());
        (out, bytes, len)
    };
    let (a, ca, la) = run(&mut dec, true);
    let (b, cb, lb) = run(&mut dec, false);
    println!(
        "{} tokens, {} rounds ({} drafts accepted of {}), {la} positions, {} cache bytes compared",
        a.tokens.len(),
        a.stats.rounds,
        a.stats.accepted,
        a.stats.drafted,
        ca.len()
    );
    assert!(
        a.stats.accepted > 0 && a.stats.accepted < a.stats.drafted,
        "rejections and acceptances both occur"
    );
    assert_eq!((a.tokens.clone(), la), (b.tokens.clone(), lb));
    assert_eq!(a.drafts, b.drafts, "drafts differ");
    let first = ca.iter().zip(&cb).position(|(x, y)| x != y);
    assert_eq!(first, None, "MTP cache differs at byte {first:?}");
    dec.destroy();
    dw.free(&g);
}
