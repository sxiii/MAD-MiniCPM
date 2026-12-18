//! Window timing experiments (TODO K6): shape configs interleaved in one process, and the cost of every
//! kernel family per column count by ablation. GPU time of the whole window (timestamps at its start and
//! end only), ≈ 1.6K … 7K tokens of context (16 rounds), 65536 F16 K/V.
//! `cargo test -p engine --release --test window_ab -- --ignored --nocapture`
//!
//! 1. A/B: `ROUNDS` rounds; in each, every config in turn runs 1 + `N` windows of 1, 2, 3 and 4 columns
//!    on the prompt's next tokens (all accepted; the first window after a switch is not counted). Per
//!    config and column count: median over all windows, and the median over the rounds of (round median
//!    − base's round median) — the drift of the desktop and of the context depth is common to a round.
//!    Configs: base = the process's shapes; `lanes` = the Q8_0 skeleton with K 2048 at 8 lanes (8192
//!    rows) and 16 lanes (512 rows) — other result bits, here only for its time; `w64` = `mvd_q5_k` and
//!    `mvd_q8_0` at wave64; `q8` = `mvd_q8_0` at 8 rows / 128 threads / wave64; `all` = lanes + w64 with
//!    q8's shape; `shared` = the shared expert read (`MVR_DEDUP=1`). That is `AB_SET=k6`; the default
//!    set is TODO K5's: base = the process's shapes; `hc_xp` = the first forms of the fused mixer kernels
//!    (`HC_XP=1`); `rpg4` / `rpg5` = the new part A at 4 / 5 rows per workgroup (7 and 8 spill at 4 columns); `narrowA` / `narrowB` =
//!    `MV_NARROW` from 4 columns on with the lists in `AB_NARROW_A` / `AB_NARROW_B` (defaults below). All
//!    K5 configs give base's bits. `AB_SET=k5b` (K5's second run): base, `hc_xp`, `rpg3`, `narrowA`,
//!    `narrowB`, base being whatever `HC_DOWN_RPG` the process runs with.
//!    `AB_SET=k10` (TODO K10, run with base = byte table + Q4_K bytes, before `MVR_LUT=1` became the
//!    default): base; `old` = both routed decoders in their first forms (`MVR_LUT=0`, `MVR_Q4B=0`); `lut1` =
//!    the codebook in shared memory, one nibble per lookup; `lut` = only the byte table (`MVR_LUT=2`,
//!    `MVR_Q4B=0`); `q4b` = only the Q4_K byte conversion; `lut2` = byte table + Q4_K bytes (that run's
//!    base). All give base's bits. `AB_ROUNDS` = rounds.
//!    `AB_SET=z1` (TODO Z1, 4th-column cost of the switches that lost at 3 columns): base; `w64` = as k6;
//!    `wave64` = every mat-vec at wave64 (`MV_WAVE=64`); `shared` = `MVR_DEDUP=1`; `w64sh` = both;
//!    `wave4` = every mat-vec at wave64 in 4-column windows only (`MV_WAVE4=64`, TODO Z4).
//!    `AB_SET=ma` (TODO MA1, timing of a window over two sequences): base; `ma` = the columns split over
//!    the decoder's sequence and a second one on its own state and caches (`Decoder::split_on`): 2
//!    columns = 1 + 1, 3 = 2 + 1, 4 = 2 + 2 (1 column: the plain window); `ma31` = 3 columns as 1 + 2, 4
//!    as 3 + 1. The second sequence is a copy of the first that then reads other tokens of the prompt.
//!    Before the A/B a check: while both sequences read the same tokens at the same positions, the
//!    second's columns give the first's logits bit for bit, in every split.
//! 2. Ablation (`Decoder::set_skip`, as `examples/round_profile.rs`): windows behind the sequence that
//!    are never accepted, every family left out in turn; family cost = full − without it.

use engine::decode::Decoder;
use engine::hc::HcShape;
use engine::matvec::{Rule, Shapes, parse_rules};
use engine::sample::SampleParams;
use engine::weights::load;
use gguf::GgmlType;
use gpu::Gpu;

const CTX: u32 = 65536;
/// Rounds of the A/B (`AB_ROUNDS` overrides).
const ROUNDS: usize = 8;
const N: usize = 5;
const REPS: usize = 16;
const FAMILIES: [&str; 8] = [
    "mixers", "gdn", "attn", "ple", "routed", "shared", "head", "sampler",
];

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

#[test]
#[ignore = "needs the GPU"]
fn window_ab() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let set = std::env::var("AB_SET").unwrap_or_default();
    let depth = match set.as_str() {
        "sparse" | "route" => 4096,
        "score" | "topk" => 65536,
        _ => 0,
    };
    let prompt = tok.encode(&text, true);
    assert!(prompt.len() >= 12000, "prompt too short");
    let ids: Vec<u32> = prompt.into_iter().cycle().take(depth + 12000).collect();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        if depth == 0 { CTX } else { 131072 },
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
    let pos = std::cell::Cell::new(0usize);
    // the second sequence of `AB_SET=ma`: its position, and where in the prompt its tokens come from
    let (pos_b, tok_b) = (
        std::cell::Cell::new(0usize),
        std::cell::Cell::new(8000usize),
    );
    // one accepted window on the next tokens; GPU µs when span timing is on. `split` = (a, b): the
    // window's columns are a of the decoder's sequence and b of the second one
    let run = |dec: &mut Decoder, cols: usize, split: Option<(usize, usize)>| {
        let (p, pb, tb) = (pos.get(), pos_b.get(), tok_b.get());
        let Some((a, b)) = split else {
            let pl = ples(p, cols);
            let (_, t) = dec
                .window(&ids[p..p + cols], p as u32, &pl, &vec![greedy; cols])
                .unwrap();
            dec.accept(cols as u32);
            pos.set(p + cols);
            return t.map_or(0.0, |t| t.total_us);
        };
        assert_eq!(a + b, cols);
        let mut pl = ples(p, a);
        pl.extend(ples(tb, b));
        let (picks, t) = dec
            .window_split(
                (&ids[p..p + a], p as u32),
                (&ids[tb..tb + b], pb as u32),
                &pl,
                &vec![greedy; cols],
            )
            .unwrap();
        assert!(
            picks
                .iter()
                .all(|p| p.token < 248320 && p.margin.is_finite())
        );
        dec.accept(a as u32);
        dec.accept_split(b as u32);
        pos.set(p + a);
        pos_b.set(pb + b);
        tok_b.set(tb + b);
        t.map_or(0.0, |t| t.total_us)
    };
    #[cfg(feature = "kernel-tuning")]
    let select: fn(&mut Decoder<'_>, &str) -> gpu::Result<()> = if set == "route" {
        |dec, name| dec.set_route(name)
    } else {
        |dec, name| dec.set_attention_grid(name)
    };
    #[cfg(feature = "kernel-tuning")]
    let shapes = std::env::var(if depth == 0 {
        "GDN_WIN_SHAPES"
    } else {
        "DECODE_GRIDS"
    })
    .unwrap_or_default();
    #[cfg(feature = "kernel-tuning")]
    if set == "delta" {
        assert!(!shapes.is_empty(), "use tools/tune.sh --only delta");
        check_delta(&mut dec, &ids, &ples, &shapes);
    } else if depth > 0 {
        assert!(!shapes.is_empty(), "use tools/tune.sh with a decode family");
        select(&mut dec, "base").unwrap();
        for p in (0..depth).step_by(2048) {
            dec.prefill(&ids[p..p + 2048], p as u32, &ples(p, 2048), false)
                .unwrap();
        }
        pos.set(depth);
        // Complete one more block to exercise partial score tiles, then compare
        // all four widths on exactly the same state and position.
        run(&mut dec, 4, None);
        dec.flush().unwrap();
        check_grid(&mut dec, &ids, &ples, shapes.split(','), pos.get(), select);
    }
    #[cfg(not(feature = "kernel-tuning"))]
    assert!(set != "delta" && depth == 0, "build with kernel-tuning");
    for _ in 0..400 {
        run(&mut dec, 4, None);
    }
    if set == "ma" {
        // The check: the second sequence is a copy; on the same tokens at the same positions its
        // columns are the first's, bit for bit. Windows of 1 column of each, so every split's first
        // column of both sequences is compared, over 6 windows per split (commits included).
        dec.split_on().unwrap();
        for (a, b) in [(1usize, 1usize), (2, 1), (1, 2), (2, 2), (3, 1), (1, 3)] {
            for _ in 0..6 {
                let (n, p) = (a.min(b), pos.get());
                let mut pl = ples(p, a);
                pl.extend(ples(p, b));
                dec.window_split(
                    (&ids[p..p + a], p as u32),
                    (&ids[p..p + b], p as u32),
                    &pl,
                    &vec![greedy; a + b],
                )
                .unwrap();
                for c in 0..n {
                    let (la, lb) = (
                        dec.window_logits(c as u32).unwrap(),
                        dec.window_logits((a + c) as u32).unwrap(),
                    );
                    assert!(la.iter().all(|x| x.is_finite()));
                    let same = la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits());
                    assert!(same, "split {a} + {b} at {p}: column {c} differs");
                }
                // both keep the columns they share
                dec.accept(n as u32);
                dec.accept_split(n as u32);
                pos.set(p + n);
            }
        }
        println!("split check: the second sequence's columns = the first's, 6 splits × 6 windows");
        // from here on the second sequence reads other tokens
        dec.split_on().unwrap();
        pos_b.set(pos.get());
    }
    dec.set_span(true).unwrap();
    let base = dec.mv_shapes();
    let mut rules = [None; 8];
    rules[0] = Some(Rule {
        ty: GgmlType::Q8_0,
        k: 2048,
        rows: 8192,
        lpr: 8,
        wg: 256,
    });
    rules[1] = Some(Rule {
        ty: GgmlType::Q8_0,
        k: 2048,
        rows: 512,
        lpr: 16,
        wg: 64,
    });
    let w64 = [Some(64), Some(64)];
    let hc = dec.hc_shape();
    let k6: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        ("lanes", Shapes { rules, ..base }, hc),
        (
            "w64",
            Shapes {
                mvd_wave: w64,
                ..base
            },
            hc,
        ),
        (
            "q8",
            Shapes {
                mvd8: (8, 128),
                mvd_wave: [None, Some(64)],
                ..base
            },
            hc,
        ),
        (
            "all",
            Shapes {
                rules,
                mvd8: (8, 128),
                mvd_wave: w64,
                ..base
            },
            hc,
        ),
        (
            "shared",
            Shapes {
                dedup: true,
                ..base
            },
            hc,
        ),
    ];
    let narrow = |var: &str, default: &str| Shapes {
        narrow: parse_rules(&std::env::var(var).unwrap_or_else(|_| default.to_string())),
        narrow_cols: 4,
        ..base
    };
    let k5: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        ("hc_xp", base, HcShape { xp: true, ..hc }),
        ("rpg4", base, HcShape { down_rpg: 4, ..hc }),
        ("rpg5", base, HcShape { down_rpg: 5, ..hc }),
        (
            "narrowA",
            narrow("AB_NARROW_A", "q8_0/2048/8192=8x256,q8_0/2048/512=16x64"),
            hc,
        ),
        (
            "narrowB",
            narrow(
                "AB_NARROW_B",
                "q8_0/2048/8192=4x256,q8_0/2048/512=8x64,q8_0/512/2048=4x256",
            ),
            hc,
        ),
    ];
    // K5 second run: base = the process's mixer shape (run with HC_DOWN_RPG=4), 3 rows per workgroup
    let k5b: Vec<(&str, Shapes, HcShape)> = vec![
        k5[0],
        k5[1],
        ("rpg3", base, HcShape { down_rpg: 3, ..hc }),
        k5[4],
        k5[5],
    ];
    let mvr = |lut: u32, q4b: bool| Shapes {
        mvr_lut: lut,
        mvr_q4b: q4b,
        ..base
    };
    let k10: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        ("old", mvr(0, false), hc),
        ("lut1", mvr(1, true), hc),
        ("lut", mvr(2, false), hc),
        ("lut2", mvr(2, true), hc),
        ("q4b", mvr(0, true), hc),
    ];
    // TODO Z1: the switches that looked like losses at 3 columns, for their 4th-column cost; `MVR_AHEAD`
    // and `ATTN_SCORE_WIN` are per process, so the script runs this set under each of them
    let z1: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        (
            "w64",
            Shapes {
                mvd_wave: w64,
                ..base
            },
            hc,
        ),
        ("wave64", Shapes { wave: 64, ..base }, hc),
        (
            "shared",
            Shapes {
                dedup: true,
                ..base
            },
            hc,
        ),
        (
            "w64sh",
            Shapes {
                mvd_wave: w64,
                dedup: true,
                ..base
            },
            hc,
        ),
        (
            "wave4",
            Shapes {
                wave4: Some(64),
                ..base
            },
            hc,
        ),
    ];
    let ma: Vec<(&str, Shapes, HcShape)> =
        vec![("base", base, hc), ("ma", base, hc), ("ma31", base, hc)];
    let mut configs = match set.as_str() {
        // Interleave distinct shapes from the single-sequence sets in one load.
        // Leave the split-sequence control in its own process.
        "tune" => {
            let mut merged = Vec::new();
            for cfg in k6.into_iter().chain(k5).chain(k5b).chain(k10).chain(z1) {
                if !merged
                    .iter()
                    .any(|&(_, mv, mix)| (mv, mix) == (cfg.1, cfg.2))
                {
                    merged.push(cfg);
                }
            }
            merged
        }
        #[cfg(feature = "kernel-tuning")]
        "delta" | "score" | "sparse" | "route" | "topk" => std::iter::once("base")
            .chain(shapes.split(','))
            .map(|name| (name, base, hc))
            .collect(),
        "ma" => ma,
        "z1" => z1,
        "k10" => k10,
        "k6" => k6,
        "k5b" => k5b,
        _ => k5,
    };
    if let Ok(skip) = std::env::var("TUNE_AB_SKIP") {
        configs.retain(|(name, _, _)| *name == "base" || !skip.split(',').any(|s| s == *name));
    }
    // mv_cols and window_vs_steps test consistency *within* a setting. A
    // consistent change to all widths also needs a comparison to the default.
    #[cfg(feature = "kernel-tuning")]
    if set == "tune" {
        dec.flush().unwrap();
        let names = configs
            .iter()
            .map(|c| c.0)
            .filter(|name| !matches!(*name, "base" | "lanes" | "all"));
        check_grid(&mut dec, &ids, &ples, names, pos.get(), |dec, name| {
            let &(_, mv, mix) = configs.iter().find(|c| c.0 == name).unwrap();
            dec.set_mv_shapes(mv)?;
            dec.set_hc_shape(mix)
        });
    }
    // the columns of a config's window by sequence (TODO MA1)
    let split_of = |name: &str, cols: usize| match (name, cols) {
        ("ma" | "ma31", 2) => Some((1, 1)),
        ("ma", 3) => Some((2, 1)),
        ("ma", 4) => Some((2, 2)),
        ("ma31", 3) => Some((1, 2)),
        ("ma31", 4) => Some((3, 1)),
        _ => None,
    };
    let rounds: usize =
        std::env::var("AB_ROUNDS").map_or(ROUNDS, |v| v.parse().expect("AB_ROUNDS"));
    let n_cfg = configs.len();
    assert!(rounds > 0 && rounds <= (ids.len() - pos.get()) / (60 * n_cfg));
    // t[config][cols - 1][round] = that round's windows
    let mut t = vec![vec![vec![Vec::new(); rounds]; 4]; n_cfg];
    for round in 0..rounds {
        // the context grows by 60 tokens per config: every other round runs them in reverse order
        let mut order: Vec<usize> = (0..n_cfg).collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for ci in order {
            #[cfg(feature = "kernel-tuning")]
            if set == "delta" {
                dec.set_window_delta(configs[ci].0).unwrap();
            } else if depth > 0 {
                select(&mut dec, configs[ci].0).unwrap();
            }
            dec.set_mv_shapes(configs[ci].1).unwrap();
            dec.set_hc_shape(configs[ci].2).unwrap();
            for cols in 1..=4usize {
                let sp = split_of(configs[ci].0, cols);
                run(&mut dec, cols, sp);
                for _ in 0..N {
                    t[ci][cols - 1][round].push(run(&mut dec, cols, sp));
                }
            }
        }
    }
    dec.set_mv_shapes(base).unwrap();
    dec.set_hc_shape(hc).unwrap();
    println!(
        "A/B, GPU µs per window: median of {} windows; (median over {rounds} rounds of the difference to base in the same round)",
        rounds * N
    );
    println!(
        "config        1 col            2 col            3 col            4 col            4th column"
    );
    for ci in 0..n_cfg {
        let mut line = format!("AB {:<8}", configs[ci].0);
        let mut med = [0f64; 4];
        for c in 0..4 {
            med[c] = median(t[ci][c].concat());
            let d: Vec<f64> = (0..rounds)
                .map(|r| median(t[ci][c][r].clone()) - median(t[0][c][r].clone()))
                .collect();
            line += &format!("  {:7.0} ({:+5.0})", med[c], median(d));
        }
        println!("{line}  {:7.0}", med[3] - med[2]);
    }
    let pos = pos.get();
    println!("context at the end of the A/B: {pos} tokens");
    if set == "ma" {
        println!("second sequence: {} tokens", pos_b.get());
    }

    if set == "delta" || depth > 0 {
        dec.destroy();
        dw.free(&g);
        return;
    }
    // 2. ablation
    dec.flush().unwrap();
    let all = FAMILIES.join(",");
    let skips: Vec<(&str, &str)> = [("full", "")]
        .into_iter()
        .chain(FAMILIES.iter().map(|f| (*f, *f)))
        .chain([("all", all.as_str())])
        .collect();
    let mut cost = vec![[0f64; 4]; skips.len()];
    for cols in 1..=4usize {
        let mut v: Vec<Vec<f64>> = vec![Vec::new(); skips.len()];
        for i in 0..REPS {
            let q = pos - 4 * (i + 1);
            let pl = ples(q, cols);
            for (j, (_, skip)) in skips.iter().enumerate() {
                dec.set_skip(skip).unwrap();
                let (_, tm) = dec
                    .window(&ids[q..q + cols], q as u32, &pl, &vec![greedy; cols])
                    .unwrap();
                dec.accept(0);
                v[j].push(tm.unwrap().total_us);
            }
        }
        for (j, v) in v.into_iter().enumerate() {
            cost[j][cols - 1] = median(v);
        }
    }
    dec.set_skip("").unwrap();
    println!(
        "ablation, GPU µs per window (median of {REPS}): family = full − window without it; `all` = what stays with every family out"
    );
    println!("family        1 col    2 col    3 col    4 col   2nd col  3rd col  4th col");
    for (j, (name, _)) in skips.iter().enumerate() {
        let c: [f64; 4] = std::array::from_fn(|i| {
            if j == 0 || *name == "all" {
                cost[j][i]
            } else {
                cost[0][i] - cost[j][i]
            }
        });
        println!(
            "ABL {name:<8} {:7.0}  {:7.0}  {:7.0}  {:7.0}   {:7.0}  {:7.0}  {:7.0}",
            c[0],
            c[1],
            c[2],
            c[3],
            c[1] - c[0],
            c[2] - c[1],
            c[3] - c[2]
        );
    }
    dec.destroy();
    dw.free(&g);
}

/// Every setting must reproduce every output bit before the timed rounds. Exercise
/// rejected columns, a zero commit, each accepted length, and a standalone flush.
#[cfg(feature = "kernel-tuning")]
fn check_delta(
    dec: &mut Decoder,
    ids: &[u32],
    ples: &impl Fn(usize, usize) -> Vec<f32>,
    shapes: &str,
) {
    let mut reference = Vec::new();
    for shape in std::iter::once("base").chain(shapes.split(',')) {
        dec.reset().unwrap();
        dec.set_window_delta(shape).unwrap();
        let mut bits = Vec::new();
        let mut pos = 0;
        for (width, accepted) in [(4, 0), (1, 1), (3, 2), (4, 3), (4, 4), (2, 1), (1, 1)] {
            dec.window(
                &ids[pos..pos + width],
                pos as u32,
                &ples(pos, width),
                &vec![SampleParams::greedy(); width],
            )
            .unwrap();
            for c in 0..width as u32 {
                for values in [
                    dec.window_residual(c).unwrap(),
                    dec.window_logits(c).unwrap(),
                ] {
                    assert!(values.iter().all(|v| v.is_finite()));
                    bits.extend(values.into_iter().map(f32::to_bits));
                }
            }
            dec.accept(accepted);
            pos += accepted as usize;
            if width == 2 {
                dec.flush().unwrap();
            }
        }
        if shape == "base" {
            reference = bits;
        } else {
            assert!(reference == bits, "GDN window output mismatch at {shape}");
            println!("DELTA_BITS {shape} {}", bits.len());
        }
    }
    dec.reset().unwrap();
    dec.set_window_delta("base").unwrap();
}

#[cfg(feature = "kernel-tuning")]
fn check_grid<'a>(
    dec: &mut Decoder,
    ids: &[u32],
    ples: &impl Fn(usize, usize) -> Vec<f32>,
    shapes: impl Iterator<Item = &'a str>,
    pos: usize,
    select: impl Fn(&mut Decoder, &str) -> gpu::Result<()>,
) {
    let mut reference = Vec::new();
    for shape in std::iter::once("base").chain(shapes) {
        select(dec, shape).unwrap();
        let mut bits = Vec::new();
        for width in 1..=4 {
            dec.window(
                &ids[pos..pos + width],
                pos as u32,
                &ples(pos, width),
                &vec![SampleParams::greedy(); width],
            )
            .unwrap();
            for c in 0..width as u32 {
                for values in [
                    dec.window_residual(c).unwrap(),
                    dec.window_logits(c).unwrap(),
                ] {
                    assert!(values.iter().all(|v| v.is_finite()));
                    bits.extend(values.into_iter().map(f32::to_bits));
                }
            }
            dec.accept(0);
        }
        if shape == "base" {
            reference = bits;
        } else {
            assert!(reference == bits, "decode mismatch at {shape} depth {pos}");
            println!("GRID_BITS {shape} {pos} {}", bits.len());
        }
    }
    select(dec, "base").unwrap();
}
