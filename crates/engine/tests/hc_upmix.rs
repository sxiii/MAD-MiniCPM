//! todo/2026-12-09-prefill.md F14: the prefill mixer's up product and its last part in one kernel
//! (`pf_hc_upmix.comp`) against the two kernels of today (`gemm_f16.comp` 8192 × 256, then
//! `pf_hc_post.comp`), single f16, synthetic operands, no model file: `mixed` and its f16 tiles bit for
//! bit, then both timed — the pair as one submission with its barrier, each kernel alone, and the mixer's
//! first part (`pf_hc_pre.comp`) for scale.
//! `cargo test -p engine --release --test hc_upmix -- --ignored --nocapture`
//!   HU_TOKENS=2048   tokens (a served chunk); the first HU_TOKENS − 48 are compared as well (a count that
//!                    ends inside a tile)
//!   HU_REPS=20       timed submissions
//!   HU_FORMS=WG.TN.TI.XI,… only these shapes of the fused kernel
//!   HU_ABL=1|2|4     timing experiments (the kernel's `ABL`: parts left out, results wrong and not asserted)
use engine::gemm::{Gemm, pad, w_bytes, x_bytes};
use gpu::{Args, Gpu, Heap, Staging, kernels};
use reference::ops::f32_to_f16;

#[repr(C)]
#[derive(Clone, Copy)]
struct PostArgs {
    res: u64,
    scale: u64,
    gamma: u64,
    g: u64,
    mixed: u64,
    mixed16: u64,
    mixed_lo: u64,
}
unsafe impl Args for PostArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct UpMixArgs {
    a: u64,
    b: u64,
    res: u64,
    scale: u64,
    gamma: u64,
    mixed: u64,
    mixed16: u64,
    n: u32,
    n_pad: u32,
}
unsafe impl Args for UpMixArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PreArgs {
    res: u64,
    outv: u64,
    inj: u64,
    gamma: u64,
    res_out: u64,
    xn: u64,
    scale: u64,
    xn32: u64,
    xn_lo: u64,
    eps: f32,
    pad: u32,
}
unsafe impl Args for PreArgs {}

fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key).map_or(default, |v| {
        v.parse().unwrap_or_else(|_| panic!("{key} = {v}"))
    })
}

fn rnd(seed: u32) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    }
}

fn f32s(n: usize, seed: u32, scale: f32, offset: f32) -> Vec<u8> {
    let mut r = rnd(seed);
    (0..n)
        .flat_map(|_| (r() * scale + offset).to_le_bytes())
        .collect()
}

fn f16s(n: usize, seed: u32, scale: f32) -> Vec<u8> {
    let mut r = rnd(seed);
    (0..n)
        .flat_map(|_| f32_to_f16(r() * scale).to_le_bytes())
        .collect()
}

fn upload(g: &Gpu, st: &mut Staging, b: &gpu::Buffer, data: &[u8]) {
    for (i, piece) in data.chunks(32 << 20).enumerate() {
        st.upload(g, b, (i as u64) << 25, piece).unwrap();
        st.flush(g).unwrap();
    }
}

fn download(g: &Gpu, b: &gpu::Buffer, bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    for (i, piece) in out.chunks_mut(32 << 20).enumerate() {
        g.download(b, (i as u64) << 25, piece).unwrap();
    }
    out
}

/// Index of activation k of token t in f16 tiles with K = 16 kg (`inc/pf.glsl`).
fn tile16(t: usize, k: usize, kg: usize) -> usize {
    (((t >> 6) * kg + (k >> 4)) * 64 + (t & 63)) * 16 + (k & 15)
}

fn median(g: &Gpu, reps: u32, f: impl FnOnce(&mut gpu::Recorder<'_>)) -> (f64, f64) {
    let mut r = g.record(true).unwrap();
    f(&mut r);
    r.barrier();
    let c = r.finish().unwrap();
    let mut us: Vec<f64> = (0..reps.max(1))
        .map(|_| g.run(&c).unwrap().unwrap().total_us)
        .collect();
    us.sort_by(f64::total_cmp);
    (us[us.len() / 2], us[0])
}

#[test]
#[ignore = "needs the GPU"]
fn upmix_vs_pair() {
    let g = Gpu::new().unwrap();
    let gm = Gemm::new(&g, false).unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let (n, reps) = (env_u32("HU_TOKENS", 2048), env_u32("HU_REPS", 20));
    let np = pad(n);
    // WG.TN.TI.XI: threads of a workgroup, token tiles and element tiles of a wave, grid x along the elements
    let list = std::env::var("HU_FORMS").unwrap_or_else(|_| {
        "64.2.1.0,256.1.1.0,256.1.1.1,128.2.1.1,64.4.1.1,128.1.2.1,64.1.2.1,64.2.2.1".into()
    });
    let forms: Vec<[u32; 4]> = list
        .split(',')
        .map(|f| {
            let v: Vec<u32> = f.split('.').map(|x| x.parse().expect("HU_FORMS")).collect();
            assert_eq!(v.len(), 4, "HU_FORMS = WG.TN.TI.XI,…");
            [v[0], v[1], v[2], v[3]]
        })
        .collect();
    let name = |f: [u32; 4]| format!("{}.{}.{}.{}", f[0], f[1], f[2], f[3]);
    let post = g
        .kernel("pf_hc_post", kernels::PF_HC_POST, 32, &[])
        .unwrap();
    let pre = g.kernel("pf_hc_pre", kernels::PF_HC_PRE, 32, &[]).unwrap();
    let fused: Vec<gpu::Kernel> = forms
        .iter()
        .map(|&[wg, tn, ti, xi]| {
            let abl = env_u32("HU_ABL", 0);
            g.kernel(
                "pf_hc_upmix",
                kernels::PF_HC_UPMIX,
                32,
                &[wg, tn, abl, ti, xi],
            )
            .unwrap()
        })
        .collect();
    let t = np as usize;
    // up weights (8192 × 256) and lo (tokens × 256) as f16 tiles straight in tile order; g = O(1)
    let a16 = f16s((w_bytes(8192, 256) / 2) as usize, 1, 0.5);
    let b16 = f16s((x_bytes(np, 256) / 2) as usize, 2, 2.0);
    let res = f32s(t * 8192, 3, 4.0, 0.0);
    let scale = f32s(t * 4, 4, 0.2, 0.6);
    let gamma = f32s(8192, 5, 0.5, 1.0);
    let buf = |bytes: usize| {
        g.buffer(Heap::Device, (bytes as u64).next_multiple_of(256))
            .unwrap()
    };
    let (ba, bb, bres, bscale, bgamma) = (
        buf(a16.len()),
        buf(b16.len()),
        buf(res.len()),
        buf(scale.len()),
        buf(gamma.len()),
    );
    for (b, d) in [
        (&ba, &a16),
        (&bb, &b16),
        (&bres, &res),
        (&bscale, &scale),
        (&bgamma, &gamma),
    ] {
        upload(&g, &mut st, b, d);
    }
    let (m32, m16) = (t * 2048 * 4, t * 2048 * 2);
    let (bg, bm, bm16, bm2, bm16_2) = (buf(t * 8192 * 4), buf(m32), buf(m16), buf(m32), buf(m16));
    // pre's outputs: res_out, xn tiles, scale
    let (bro, bxn, bsc2) = (buf(res.len()), buf(t * 8192 * 2), buf(scale.len()));
    let rec_up = |r: &mut gpu::Recorder<'_>| {
        gm.record_mul(r, ba.addr, 8192, 256, bb.addr, 0, n, bg.addr, 8192)
    };
    let rec_post = |r: &mut gpu::Recorder<'_>, n: u32| {
        r.dispatch(
            &post,
            [8, n, 1],
            &PostArgs {
                res: bres.addr,
                scale: bscale.addr,
                gamma: bgamma.addr,
                g: bg.addr,
                mixed: bm.addr,
                mixed16: bm16.addr,
                mixed_lo: 0,
            },
        );
    };
    let rec_fused = |r: &mut gpu::Recorder<'_>, i: usize, n: u32| {
        let [wg, tn, ti, xi] = forms[i];
        let (el, tok) = (2048 / (16 * ti), np / (16 * tn));
        r.dispatch(
            &fused[i],
            if xi != 0 {
                [el.div_ceil(wg / 32), tok, 1]
            } else {
                [tok.div_ceil(wg / 32), el, 1]
            },
            &UpMixArgs {
                a: ba.addr,
                b: bb.addr,
                res: bres.addr,
                scale: bscale.addr,
                gamma: bgamma.addr,
                mixed: bm2.addr,
                mixed16: bm16_2.addr,
                n,
                n_pad: np,
            },
        );
    };
    // bits: all tokens, and a count that ends inside a tile
    for nn in [n, n - 48] {
        g.once(|r| {
            rec_up(r);
            r.barrier();
            rec_post(r, nn);
        })
        .unwrap();
        let (want, want16) = (download(&g, &bm, m32), download(&g, &bm16, m16));
        let sum: f64 = want
            .chunks_exact(4)
            .take(nn as usize * 2048)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()).abs() as f64)
            .sum();
        assert!(sum.is_finite() && sum > 0.0, "the reference mix is empty");
        for i in 0..forms.len() {
            g.once(|r| rec_fused(r, i, nn)).unwrap();
            let (got, got16) = (download(&g, &bm2, m32), download(&g, &bm16_2, m16));
            let (mut d32, mut d16, mut worst) = (0usize, 0usize, 0f32);
            for tok in 0..nn as usize {
                for e in 0..2048usize {
                    let at = (tok * 2048 + e) * 4;
                    if got[at..at + 4] != want[at..at + 4] {
                        d32 += 1;
                        let f = |v: &[u8]| f32::from_le_bytes(v[at..at + 4].try_into().unwrap());
                        worst = worst.max((f(&got) - f(&want)).abs());
                    }
                    let h = tile16(tok, e, 128) * 2;
                    d16 += (got16[h..h + 2] != want16[h..h + 2]) as usize;
                }
            }
            println!(
                "bits {} tokens {nn}: mixed {d32} of {} differ (largest {worst:e}), f16 tiles {d16}",
                name(forms[i]),
                nn as usize * 2048
            );
            assert!(
                worst < 1e-5 || env_u32("HU_ABL", 0) != 0,
                "the fused mix is off"
            );
        }
    }
    let mac = 8192.0 * 256.0 * np as f64;
    let (up_us, _) = median(&g, reps, |r| rec_up(r));
    let (post_us, _) = median(&g, reps, |r| rec_post(r, n));
    let pair = |g: &Gpu| {
        median(g, reps, |r| {
            rec_up(r);
            r.barrier();
            rec_post(r, n);
        })
    };
    let (pre_us, _) = median(&g, reps, |r| {
        r.dispatch(
            &pre,
            [4, n, 1],
            &PreArgs {
                res: bres.addr,
                outv: 0,
                inj: 0,
                gamma: bgamma.addr,
                res_out: bro.addr,
                xn: bxn.addr,
                scale: bsc2.addr,
                xn32: 0,
                xn_lo: 0,
                eps: 1e-6,
                pad: 0,
            },
        );
    });
    let mut p = vec![pair(&g).0];
    let mut row = Vec::new();
    for i in 0..forms.len() {
        if i == forms.len() / 2 {
            p.push(pair(&g).0);
        }
        row.push(median(&g, reps, |r| rec_fused(r, i, n)));
    }
    p.push(pair(&g).0);
    p.sort_by(f64::total_cmp);
    println!(
        "tokens {n}: up alone {up_us:.0} us ({:.1} TMAC/s), post alone {post_us:.0} us, pre alone (no combine) {pre_us:.0} us",
        mac / 1e6 / up_us
    );
    println!(
        "pair (up, barrier, post): {:.0} / {:.0} / {:.0} us",
        p[0], p[1], p[2]
    );
    let mut best = 0;
    for (i, &(med, min)) in row.iter().enumerate() {
        println!(
            "fused {:<10} {med:>7.0} us  min {min:>7.0}  {:>+6.1} % of the pair",
            name(forms[i]),
            (med / p[1] - 1.0) * 100.0
        );
        if med < row[best].0 {
            best = i;
        }
    }
    println!(
        "best: PF_HC_FUSE={} gain_us={:.1} pair_us={:.1}",
        name(forms[best]),
        p[1] - row[best].0,
        p[1]
    );
    for b in [
        ba, bb, bres, bscale, bgamma, bg, bm, bm16, bm2, bm16_2, bro, bxn, bsc2,
    ] {
        g.free(b);
    }
    for k in fused {
        g.destroy_kernel(k);
    }
    g.destroy_kernel(post);
    g.destroy_kernel(pre);
    st.destroy(&g);
    gm.destroy(&g);
}
