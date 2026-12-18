//! todo/2026-12-09-prefill.md F15: the forms of the dense prefill product (`gemm_f16.comp`, single f16) —
//! the block of C a workgroup owns (64 × 512 today, 128 × 256, 256 × 128, 512 × 64), which of rows and
//! tokens the grid's fast axis counts, and the next k-step's operands loaded ahead of the products — on
//! the shapes of the served prefill, synthetic operands, no model file. Every form must give the bits of
//! the form before; then each is timed, and the forms are ranked by the dispatches of one chunk.
//! `cargo test -p engine --release --test gemm_forms -- --ignored --nocapture`
//!   GF_TOKENS=2048   tokens of the product (a served chunk)
//!   GF_REPS=20       timed submissions per form
//!   GF_FORMS=wm.xrows.ahead,…   only these forms (`gemm_form_chain`: the one form to run)
//!   GF_SHAPE=qkvz    only this shape
use engine::gemm::{Form, Gemm, pad, w_bytes, x_bytes};
use gpu::{Gpu, Heap, Staging};
use reference::ops::f32_to_f16;

/// (label, rows, K, K segments, dispatches of a 2,048-token chunk — `prefill_profile`, F25b)
const SHAPES: [(&str, u32, u32, u32, u32); 8] = [
    ("qkvz", 12288, 2048, 1, 30),
    ("hc_down", 260, 8192, 16, 82),
    ("hc_up", 8192, 256, 1, 82),
    ("attn_q", 8192, 2048, 1, 10),
    ("ssm_out", 2048, 4096, 1, 30),
    ("attn_out", 2048, 4096, 1, 10),
    ("sh_gate", 512, 2048, 1, 80),
    ("sh_down", 2048, 512, 1, 40),
];

fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key).map_or(default, |v| {
        v.parse().unwrap_or_else(|_| panic!("{key} = {v}"))
    })
}

fn forms() -> Vec<Form> {
    if let Ok(list) = std::env::var("GF_FORMS") {
        return list
            .split(',')
            .map(|f| {
                let v: Vec<u32> = f.split('.').map(|x| x.parse().expect("GF_FORMS")).collect();
                assert_eq!(v.len(), 3, "GF_FORMS = wm.xrows.ahead,…");
                Form {
                    wm: v[0],
                    xrows: v[1] != 0,
                    ahead: v[2],
                }
            })
            .collect();
    }
    let mut all = Vec::new();
    for ahead in [0, 4, 16] {
        for xrows in [false, true] {
            for wm in [1, 2, 4, 8] {
                all.push(Form { wm, xrows, ahead });
            }
        }
    }
    all.push(Form {
        wm: 1,
        xrows: false,
        ahead: 2,
    });
    all.push(Form {
        wm: 1,
        xrows: false,
        ahead: 8,
    });
    all
}

fn name(f: Form) -> String {
    format!("{}.{}.{}", f.wm, f.xrows as u32, f.ahead)
}

/// Index of element (r, k) in the tile layout: [tile of 64][k / 16][r in tile][16].
fn at(r: usize, k: usize, kk: usize) -> usize {
    (r / 64) * (kk / 16) * 1024 + (k / 16) * 1024 + (r % 64) * 16 + k % 16
}

fn f16_to_f64(h: u16) -> f64 {
    let (s, e, f) = ((h >> 15) as i32, ((h >> 10) & 31) as i32, (h & 1023) as f64);
    let v = if e == 0 {
        f * 2f64.powi(-24)
    } else {
        (1.0 + f / 1024.0) * 2f64.powi(e - 15)
    };
    if s == 1 { -v } else { v }
}

/// f16 tiles of `n` values in (−1, 1), straight in tile order.
fn tiles(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .flat_map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            f32_to_f16((s >> 24) as u8 as i8 as f32 / 128.0).to_le_bytes()
        })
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

struct Case {
    label: &'static str,
    rows: u32,
    k: u32,
    segs: u32,
    count: u32,
    n: u32,
    a: gpu::Buffer,
    b: gpu::Buffer,
    c: gpu::Buffer,
    a16: Vec<u8>,
    b16: Vec<u8>,
    c_bytes: usize,
}

impl Case {
    fn new(g: &Gpu, st: &mut Staging, shape: (&'static str, u32, u32, u32, u32), n: u32) -> Case {
        let (label, rows, k, segs, count) = shape;
        let (m, np) = (pad(rows), pad(n));
        let a16 = tiles((w_bytes(rows, k) / 2) as usize, rows * 31 + k);
        let b16 = tiles((x_bytes(n, k) / 2) as usize, k * 7 + n);
        let c_bytes = (segs * np * m * 4) as usize;
        let buf = |bytes: usize| {
            g.buffer(Heap::Device, (bytes as u64).next_multiple_of(256))
                .unwrap()
        };
        let (a, b, c) = (buf(a16.len()), buf(b16.len()), buf(c_bytes));
        upload(g, st, &a, &a16);
        upload(g, st, &b, &b16);
        Case {
            label,
            rows,
            k,
            segs,
            count,
            n,
            a,
            b,
            c,
            a16,
            b16,
            c_bytes,
        }
    }

    fn record(&self, gm: &Gemm, r: &mut gpu::Recorder<'_>, form: Form) {
        gm.form.set(form);
        let m = pad(self.rows);
        let c_seg = if self.segs == 1 { 0 } else { pad(self.n) * m };
        gm.record_mul_seg(
            r,
            self.a.addr,
            self.rows,
            self.k,
            self.b.addr,
            0,
            self.n,
            self.c.addr,
            m,
            self.segs,
            c_seg,
        );
    }

    /// Median and minimum µs of `reps` submissions of the one product.
    fn time(&self, g: &Gpu, gm: &Gemm, form: Form, reps: u32) -> (f64, f64) {
        let mut r = g.record(true).unwrap();
        self.record(gm, &mut r, form);
        r.barrier();
        let c = r.finish().unwrap();
        let mut us: Vec<f64> = (0..reps.max(1))
            .map(|_| g.run(&c).unwrap().unwrap().total_us)
            .collect();
        us.sort_by(f64::total_cmp);
        (us[us.len() / 2], us[0])
    }

    fn result(&self, g: &Gpu, gm: &Gemm, form: Form) -> Vec<u8> {
        g.once(|r| self.record(gm, r, form)).unwrap();
        download(g, &self.c, self.c_bytes)
    }

    /// The form before against f64 sums of the same f16 operands on sampled cells (all K segments added).
    fn check(&self, c: &[u8]) {
        let (m, np, k) = (
            pad(self.rows) as usize,
            pad(self.n) as usize,
            self.k as usize,
        );
        let rd = |v: &[u8], i: usize| f16_to_f64(u16::from_le_bytes([v[2 * i], v[2 * i + 1]]));
        let mut worst = 0f64;
        for s in 0..48usize {
            let (row, tok) = (
                (s * 977 + 13) % self.rows as usize,
                (s * 613 + 5) % self.n as usize,
            );
            let (mut want, mut mag) = (0f64, 0f64);
            for kk in 0..k {
                let p = rd(&self.a16, at(row, kk, k)) * rd(&self.b16, at(tok, kk, k));
                want += p;
                mag += p.abs();
            }
            let got: f64 = (0..self.segs as usize)
                .map(|z| {
                    let i = (z * np * m + tok * m + row) * 4;
                    f32::from_le_bytes(c[i..i + 4].try_into().unwrap()) as f64
                })
                .sum();
            worst = worst.max((got - want).abs() / mag);
        }
        assert!(
            worst < 1e-5,
            "{}: the product is {worst:e} of Σ|a·b| off",
            self.label
        );
    }

    fn free(self, g: &Gpu) {
        for b in [self.a, self.b, self.c] {
            g.free(b);
        }
    }
}

fn shapes() -> Vec<(&'static str, u32, u32, u32, u32)> {
    let only = std::env::var("GF_SHAPE").ok();
    SHAPES
        .into_iter()
        .filter(|s| only.as_deref().is_none_or(|o| o == s.0))
        .collect()
}

#[test]
#[ignore = "needs the GPU"]
fn gemm_forms() {
    let g = Gpu::new().unwrap();
    let gm = Gemm::new(&g, false).unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let (n, reps) = (env_u32("GF_TOKENS", 2048), env_u32("GF_REPS", 20));
    let (forms, shapes) = (forms(), shapes());
    let base = Form::default();
    // µs per chunk by form: Σ median × dispatches
    let mut total = vec![0f64; forms.len()];
    let (mut base_total, mut base_spread) = (0f64, 0f64);
    println!(
        "tokens {n}, {reps} submissions per form; form = waves along rows . x counts rows . steps ahead"
    );
    for shape in shapes {
        let case = Case::new(&g, &mut st, shape, n);
        let want = case.result(&g, &gm, base);
        case.check(&want);
        let mut differ = 0usize;
        for &f in &forms {
            let got = case.result(&g, &gm, f);
            let d = got
                .chunks_exact(4)
                .zip(want.chunks_exact(4))
                .filter(|(x, y)| x != y)
                .count();
            if d != 0 {
                println!(
                    "{} form {}: {d} of {} values differ",
                    case.label,
                    name(f),
                    want.len() / 4
                );
            }
            differ += d;
        }
        assert_eq!(
            differ, 0,
            "{}: a form differs from the form before",
            case.label
        );
        let mac = pad(case.rows) as f64 * case.k as f64 * pad(n) as f64;
        // the form before at the start, in the middle and at the end: its spread is the noise of this table
        let mut b0 = vec![case.time(&g, &gm, base, reps).0];
        let mut row = Vec::new();
        for (i, &f) in forms.iter().enumerate() {
            if i == forms.len() / 2 {
                b0.push(case.time(&g, &gm, base, reps).0);
            }
            row.push(case.time(&g, &gm, f, reps));
        }
        b0.push(case.time(&g, &gm, base, reps).0);
        b0.sort_by(f64::total_cmp);
        let b = b0[1];
        base_total += b * case.count as f64;
        base_spread += (b0[2] - b0[0]) * case.count as f64;
        println!(
            "shape {:<8} {:>5} × {:>4} segs {:>2} ({:>4.1} G MAC, {} per chunk): all forms equal bits; before {:.0} / {:.0} / {:.0} us = {:.1} TMAC/s",
            case.label,
            case.rows,
            case.k,
            case.segs,
            mac / 1e9,
            case.count,
            b0[0],
            b0[1],
            b0[2],
            mac / 1e6 / b
        );
        for (i, (&f, &(med, min))) in forms.iter().zip(&row).enumerate() {
            total[i] += med * case.count as f64;
            println!(
                "form {:<8} {:<8} {:>8.0} us  min {:>8.0}  {:>5.1} TMAC/s  {:>+6.1} %",
                name(f),
                case.label,
                med,
                min,
                mac / 1e6 / med,
                (med / b - 1.0) * 100.0
            );
        }
        case.free(&g);
    }
    println!(
        "chunk: form before {:.2} ms (spread of its three timings {:.2} ms)",
        base_total / 1e3,
        base_spread / 1e3
    );
    let mut order: Vec<usize> = (0..forms.len()).collect();
    order.sort_by(|&x, &y| total[x].total_cmp(&total[y]));
    for &i in &order {
        println!(
            "chunk: form {:<8} {:>7.2} ms  {:>+6.1} %",
            name(forms[i]),
            total[i] / 1e3,
            (total[i] / base_total - 1.0) * 100.0
        );
    }
    let i = order[0];
    println!(
        "best: PF_GEMM_WM={} PF_GEMM_XROWS={} PF_GEMM_AHEAD={} gain_ms={:.2} spread_ms={:.2}",
        forms[i].wm,
        forms[i].xrows as u32,
        forms[i].ahead,
        (base_total - total[i]) / 1e3,
        base_spread / 1e3
    );
    st.destroy(&g);
    gm.destroy(&g);
}

/// One form on one shape for a capture (`MESA_VK_TRACE=rgp`, per submission): the last submissions are
/// the product alone. `GF_FORMS=1.0.0 GF_SHAPE=qkvz GF_REPS=2`.
#[test]
#[ignore = "needs the GPU"]
fn gemm_form_chain() {
    let g = Gpu::new().unwrap();
    let gm = Gemm::new(&g, false).unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let (n, reps) = (env_u32("GF_TOKENS", 2048), env_u32("GF_REPS", 2));
    let form = std::env::var("GF_FORMS").map_or(Form::default(), |_| forms()[0]);
    let shape = shapes()[0];
    let case = Case::new(&g, &mut st, shape, n);
    let (med, min) = case.time(&g, &gm, form, reps);
    let mac = pad(case.rows) as f64 * case.k as f64 * pad(n) as f64;
    println!(
        "gemm_form_chain {} form {} tokens {n}: {med:.0} us (min {min:.0}) = {:.1} TMAC/s",
        case.label,
        name(form),
        mac / 1e6 / med
    );
    case.free(&g);
    st.destroy(&g);
    gm.destroy(&g);
}
