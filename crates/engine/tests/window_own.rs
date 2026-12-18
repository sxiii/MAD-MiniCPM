//! Who owns the window's time (TODO P2). `window_ab`'s ablation leaves every family out in turn; full −
//! the eight family costs − the empty window left 330 … 970 µs of a 3-column window that no family owned.
//! Here every family also runs alone, two pairs are left out together, and every quantity is a difference
//! inside one repetition (the same position, the windows back to back), median over `OWN_REPS` (64).
//! GPU time of the whole window (timestamps at its start and end only), `OWN_TOKENS` (6000) tokens of
//! context, 65536 F16 K/V. Windows behind the sequence that are never accepted.
//! `cargo test -p engine --release --test window_own -- --ignored --nocapture`
//!
//!   out f    = full − window without f          what removing f saves
//!   alone f  = window with only f − empty       what f costs with nothing beside it
//!   own      = full − empty
//!   left out   = own − Σ out f                  the time no family owns by removal (window_ab's number)
//!   left alone = own − Σ alone f                ≤ 0: the families alone cover the window, the families
//!                                               overlap between barriers and `left out` is accounting
//!   pair a+b = out (a and b) − out a − out b    > 0: a and b hide each other's time
//! Second config `shared` (`MVR_DEDUP=1`, TODO K3): its full window against base's, and the routed
//! experts' `out` and `alone` under it — whether what the shared read loses sits in the routed dispatches.

use engine::decode::Decoder;
use engine::matvec::Shapes;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;

const CTX: u32 = 65536;
const FAMILIES: [&str; 8] = [
    "mixers", "gdn", "attn", "ple", "routed", "shared", "head", "sampler",
];
const PAIRS: [(usize, usize); 2] = [(4, 5), (1, 0)];

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect(name))
}

/// (median, half the interquartile range)
fn mid(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let m = if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    };
    (m, (v[3 * n / 4] - v[n / 4]) / 2.0)
}

#[test]
#[ignore = "needs the GPU"]
fn window_own() {
    let reps = env("OWN_REPS", 64);
    let tokens = env("OWN_TOKENS", 6000);
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok
        .encode(&text, true)
        .into_iter()
        .take(tokens + 8)
        .collect();
    assert_eq!(ids.len(), tokens + 8, "prompt too short");
    assert!(tokens >= 4 * (reps + 1) && tokens.is_multiple_of(4));
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let ples = |q: usize, cols: usize| {
        let mut p = Vec::with_capacity(cols * 2048);
        for r in &rows[q..q + cols] {
            p.extend(model::ple::embedding(&w, r));
        }
        p
    };
    for q in (0..tokens).step_by(4) {
        dec.window(&ids[q..q + 4], q as u32, &ples(q, 4), &vec![greedy; 4])
            .unwrap();
        dec.accept(4);
    }
    dec.flush().unwrap();
    dec.set_span(true).unwrap();
    let base = dec.mv_shapes();
    let shared = Shapes {
        dedup: true,
        ..base
    };

    // the windows of one repetition, in this order: (name, families left out)
    let nf = FAMILIES.len();
    let without = |keep: &dyn Fn(usize) -> bool| -> String {
        let v: Vec<&str> = (0..nf).filter(|&i| !keep(i)).map(|i| FAMILIES[i]).collect();
        v.join(",")
    };
    let mut skips: Vec<String> = vec![String::new(), without(&|_| false)];
    skips.extend((0..nf).map(|f| without(&|i| i != f)));
    skips.extend((0..nf).map(|f| without(&|i| i == f)));
    skips.extend(PAIRS.iter().map(|&(a, b)| without(&|i| i != a && i != b)));
    let (full, empty, out0, alone0, pair0) = (0, 1, 2, 2 + nf, 2 + 2 * nf);
    // under `shared`: full, without routed, routed alone
    let sskips = [
        String::new(),
        skips[out0 + 4].clone(),
        skips[alone0 + 4].clone(),
    ];

    println!(
        "GPU µs per window, median over {reps} repetitions of the value inside one repetition (± half the \
         interquartile range); context {tokens} tokens"
    );
    println!("row              1 col          2 col          3 col          4 col");
    let mut lines: Vec<String> = Vec::new();
    let mut add = |name: &str, v: &[Vec<f64>; 4]| {
        let mut l = format!("OWN {name:<11}");
        for c in v {
            let (m, h) = mid(c.clone());
            l += &format!("  {m:7.0} ±{h:4.0}");
        }
        lines.push(l);
    };
    let mut t = vec![vec![vec![0f64; reps]; skips.len()]; 4];
    let mut ts = vec![vec![vec![0f64; reps]; sskips.len()]; 4];
    for cols in 1..=4usize {
        for i in 0..reps {
            let q = tokens - 4 * (i + 1);
            let pl = ples(q, cols);
            let one = |dec: &mut Decoder, skip: &str| {
                dec.set_skip(skip).unwrap();
                let (_, tm) = dec
                    .window(&ids[q..q + cols], q as u32, &pl, &vec![greedy; cols])
                    .unwrap();
                dec.accept(0);
                tm.unwrap().total_us
            };
            // every other repetition runs the list backwards: a drift inside it cancels in the median
            let order = |n: usize| -> Vec<usize> {
                if i % 2 == 0 {
                    (0..n).collect()
                } else {
                    (0..n).rev().collect()
                }
            };
            for j in order(skips.len()) {
                t[cols - 1][j][i] = one(&mut dec, &skips[j]);
            }
            dec.set_mv_shapes(shared).unwrap();
            for j in order(sskips.len()) {
                ts[cols - 1][j][i] = one(&mut dec, &sskips[j]);
            }
            dec.set_skip("").unwrap();
            dec.set_mv_shapes(base).unwrap();
        }
    }
    let per = |f: &dyn Fn(usize, usize) -> f64| -> [Vec<f64>; 4] {
        std::array::from_fn(|c| (0..reps).map(|i| f(c, i)).collect())
    };
    add("full", &per(&|c, i| t[c][full][i]));
    add("empty", &per(&|c, i| t[c][empty][i]));
    add("own", &per(&|c, i| t[c][full][i] - t[c][empty][i]));
    for f in 0..nf {
        add(
            &format!("out {}", FAMILIES[f]),
            &per(&|c, i| t[c][full][i] - t[c][out0 + f][i]),
        );
    }
    for f in 0..nf {
        add(
            &format!("alone {}", FAMILIES[f]),
            &per(&|c, i| t[c][alone0 + f][i] - t[c][empty][i]),
        );
    }
    add(
        "left out",
        &per(&|c, i| {
            let s: f64 = (0..nf).map(|f| t[c][full][i] - t[c][out0 + f][i]).sum();
            t[c][full][i] - t[c][empty][i] - s
        }),
    );
    add(
        "left alone",
        &per(&|c, i| {
            let s: f64 = (0..nf).map(|f| t[c][alone0 + f][i] - t[c][empty][i]).sum();
            t[c][full][i] - t[c][empty][i] - s
        }),
    );
    for (p, &(a, b)) in PAIRS.iter().enumerate() {
        add(
            &format!("pair {}+{}", &FAMILIES[a][..3], &FAMILIES[b][..3]),
            &per(&|c, i| {
                t[c][out0 + a][i] + t[c][out0 + b][i] - t[c][pair0 + p][i] - t[c][full][i]
            }),
        );
    }
    add("shared-base", &per(&|c, i| ts[c][0][i] - t[c][full][i]));
    add("sh out rout", &per(&|c, i| ts[c][0][i] - ts[c][1][i]));
    add("sh alone ro", &per(&|c, i| ts[c][2][i] - t[c][empty][i]));
    for l in lines {
        println!("{l}");
    }
    dec.destroy();
    dw.free(&g);
}
