//! Q8_0 K/V cache (TODO A8) against the F16 cache of the parity configuration.
//!
//! 1. Cells: layer 3 is the first attention layer, so its K/V inputs are the same in both runs. Every Q8_0
//!    cell must be ggml's quantisation of the values the F16 run stored: scale = amax / 127 of its block of
//!    32, value within half a step (+ 0.124 for the f16 rounding of the scale and of the F16 value).
//! 2. The gate, same protocol and thresholds as `prefill_vs_steps` (fixed there before any measurement):
//!    a 2,624-token prompt, then 128 positions of the true continuation, teacher-forced; logits of the Q8_0
//!    run against the F16 run. mean KL ≤ 2e-2, worst ≤ 0.25, top-1 ≥ 95 %, every other position with an
//!    F16 margin < 0.5 logits, |Δ mean NLL| ≤ 0.02 nats.
//!
//! `cargo test -p engine --release --test kvq8 -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;

const CTX: u32 = 65536;

fn stats(l: &[f32]) -> (Vec<f64>, usize, f64) {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let mut p: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    let a = (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j])).unwrap();
    let b = (0..l.len())
        .filter(|&i| i != a)
        .map(|i| l[i])
        .fold(f32::MIN, f32::max);
    (p, a, (l[a] - b) as f64)
}

#[test]
#[ignore = "needs the GPU"]
fn kv_q8_vs_f16() {
    let (np, ns) = (2624usize, 128usize);
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok
        .encode(&text, true)
        .into_iter()
        .take(np + ns + 1)
        .collect();
    assert_eq!(ids.len(), np + ns + 1);
    let ple = |pos: usize| {
        let prev = [
            pos.checked_sub(1).map(|i| ids[i]),
            pos.checked_sub(2).map(|i| ids[i]),
        ];
        model::ple::embedding(&w, &model::ple::rows(&w.cfg, ids[pos], prev))
    };
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let greedy = SampleParams::greedy();
    // cells of layer 3 for the first `nc` positions, and the scored logits
    let nc = 512usize;
    let run = |q8: bool| -> (Vec<u8>, Vec<u8>, Vec<Vec<f32>>) {
        let mut dec = Decoder::with_kv(
            &g,
            &dw,
            CTX,
            w.cfg.rms_eps,
            w.cfg.rope_freq_base as f32,
            false,
            q8,
        )
        .unwrap();
        for pos in 0..np {
            dec.step_quiet(ids[pos], pos as u32, &ple(pos)).unwrap();
        }
        let cb = if q8 { 544 } else { 1024 };
        let k = dec.cache_read(0, 0, nc * cb).unwrap();
        let v = dec.cache_read(0, CTX as u64 * cb as u64, nc * cb).unwrap();
        let logits = (np..np + ns)
            .map(|pos| {
                dec.step(ids[pos], pos as u32, &ple(pos), &greedy).unwrap();
                dec.logits().unwrap()
            })
            .collect();
        dec.destroy();
        (k, v, logits)
    };
    let (kf, vf, want) = run(false);
    let (kq, vq, got) = run(true);

    // 1. cells
    let (mut worst, mut scale_off, mut blocks) = (0f64, 0usize, 0usize);
    for (f, q) in [(&kf, &kq), (&vf, &vq)] {
        for cell in 0..nc * 2 {
            let fc = &f[cell * 512..cell * 512 + 512];
            let qc = &q[cell * 272..cell * 272 + 272];
            for b in 0..8 {
                let x: Vec<f32> = (0..32)
                    .map(|i| {
                        let o = 2 * (32 * b + i);
                        quant::f16_to_f32(u16::from_le_bytes([fc[o], fc[o + 1]]))
                    })
                    .collect();
                let d = quant::f16_to_f32(u16::from_le_bytes([qc[2 * b], qc[2 * b + 1]]));
                let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
                // the scale comes from the unrounded values: allow the f16 steps of amax and of d
                if (d - amax / 127.0).abs() > 2e-3 * d.abs() {
                    scale_off += 1;
                }
                blocks += 1;
                for i in 0..32 {
                    let y = (qc[16 + 32 * b + i] as i8) as f32 * d;
                    worst = worst.max(((y - x[i]).abs() / d.max(1e-30)) as f64);
                }
            }
        }
    }
    println!(
        "layer 3, {nc} positions: {blocks} blocks, {scale_off} scales off amax / 127 by more than 0.2 %; worst |q·d − f16 value| = {worst:.3} steps"
    );
    assert_eq!(scale_off, 0);
    // half a step, plus the f16 rounding of the scale and of the F16 twin, each ≤ 127 · 2^-11 steps
    assert!(
        worst <= 0.5 + 2.0 * 127.0 / 2048.0,
        "a value is {worst} steps from its F16 twin"
    );

    // 2. gate
    let (mut kl_sum, mut kl_max, mut same, mut bad_margin) = (0f64, 0f64, 0usize, 0f64);
    let (mut nll_w, mut nll_g) = (0f64, 0f64);
    for i in 0..ns {
        let (pw, aw, margin) = stats(&want[i]);
        let (pg, ag, _) = stats(&got[i]);
        let kl: f64 = pw
            .iter()
            .zip(&pg)
            .filter(|(a, _)| **a > 0.0)
            .map(|(a, b)| a * (a / b.max(1e-300)).ln())
            .sum();
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        if aw == ag {
            same += 1;
        } else {
            bad_margin = bad_margin.max(margin);
        }
        let next = ids[np + i + 1] as usize;
        nll_w -= pw[next].max(1e-300).ln();
        nll_g -= pg[next].max(1e-300).ln();
    }
    let (kl_mean, dn) = (kl_sum / ns as f64, (nll_g - nll_w) / ns as f64);
    println!(
        "{ns} positions after {np} tokens, Q8_0 against F16 K/V: KL mean {kl_mean:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns} (largest F16 margin among the others {bad_margin:.3}); NLL F16 {:.4} Q8_0 {:.4} (Δ {dn:+.4})",
        nll_w / ns as f64,
        nll_g / ns as f64
    );
    assert!(kl_mean <= 2e-2, "mean KL {kl_mean:e}");
    assert!(kl_max <= 0.25, "worst KL {kl_max:e}");
    assert!(same * 100 >= ns * 95, "top-1 {same}/{ns}");
    assert!(
        bad_margin < 0.5,
        "a pick differs at an F16 margin of {bad_margin}"
    );
    assert!(dn.abs() <= 0.02, "NLL shift {dn}");
}
