//! Shape sweep of the window's mat-vec kernels (TODO K6): cold chains over every layer's weights, 1..4
//! columns, for every shape a kernel can take — lanes per row, threads per workgroup, rows per workgroup,
//! wave size, and for the routed experts with and without the shared read.
//! `cargo test -p engine --release --test mv_shapes -- --ignored --nocapture`
//! Lines start with `SHAPE` and are tab-separated (`bench/results/K6-*/shapes.py` reads them):
//! case, kernel form, lanes per row, workgroup threads, rows per workgroup, wave, strides / dedup, then
//! the minimum of 25 runs in µs per layer for 1, 2, 3, 4 columns and the four medians.
//! `MV_SHAPES_ONLY=<text>` keeps the cases whose label contains the text.

use engine::matvec::{Batch, MatVec, Shapes, default_lpr, unit_weights};
use engine::weights::{DeviceTensor, DeviceWeights, load};
use gpu::{Gpu, Heap};

const MAX_ROWS: u64 = 248320;
/// Minimum and median of 25 runs of a chain, µs per layer.
const RUNS: usize = 25;

struct Bench<'a> {
    g: &'a Gpu,
    mv: MatVec,
    /// 4 columns × 8192 floats of noise.
    x: u64,
    /// 4 columns × MAX_ROWS floats.
    y: u64,
}

impl Bench<'_> {
    /// Times `record(r, layer)` over all layers three times (a barrier after each), per layer.
    fn chain(&self, layers: usize, record: &dyn Fn(&mut gpu::Recorder<'_>, usize)) -> (f64, f64) {
        let mut rec = self.g.record_span().unwrap();
        for _ in 0..3 {
            for l in 0..layers {
                record(&mut rec, l);
                rec.barrier();
            }
        }
        let c = rec.finish().unwrap();
        let mut v: Vec<f64> = (0..RUNS)
            .map(|_| self.g.run(&c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        let n = (3 * layers) as f64;
        (v[0] / n, v[RUNS / 2] / n)
    }

    fn line(&self, fields: [&str; 7], t: [(f64, f64); 4]) {
        let min: Vec<String> = t.iter().map(|v| format!("{:.2}", v.0)).collect();
        let med: Vec<String> = t.iter().map(|v| format!("{:.2}", v.1)).collect();
        println!(
            "SHAPE\t{}\t{}\t{}",
            fields.join("\t"),
            min.join("\t"),
            med.join("\t")
        );
    }

    /// A dense matrix: `far` puts the columns 8192 / MAX_ROWS floats apart instead of back to back as
    /// the window does (K and `rows` floats).
    fn dense(&self, ts: &[&DeviceTensor], k: u64, rows: u32, far: bool) -> [(f64, f64); 4] {
        let (xc, yc) = if far {
            (8192, MAX_ROWS as u32)
        } else {
            (k as u32, rows)
        };
        std::array::from_fn(|c| {
            let bt = Batch::cols(c as u32 + 1, xc, yc);
            self.chain(ts.len(), &|r, l| {
                let t = ts[l];
                self.mv
                    .record_batch(r, t.ty, t.addr, k, rows, self.x, self.y, &bt);
            })
        })
    }
}

fn layers<'a>(dw: &'a DeviceWeights, pat: &str) -> Vec<&'a DeviceTensor> {
    if pat == "output.weight" {
        return vec![dw.get(pat).unwrap()];
    }
    (0..40)
        .filter_map(|il| dw.get(&format!("blk.{il}.{pat}")))
        .collect()
}

#[test]
#[ignore = "needs the GPU"]
fn mv_shapes() {
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let only = std::env::var("MV_SHAPES_ONLY").unwrap_or_default();
    let mut ar = g
        .arena(Heap::Device, 4 * (8192 + MAX_ROWS) * 4 + (1 << 20))
        .unwrap();
    let x = ar.alloc(4 * 8192 * 4).unwrap().addr;
    let y = ar.alloc(4 * MAX_ROWS * 4).unwrap().addr;
    // 4 id lists (1..=4 columns) of 32 u32 each
    let ids = ar.alloc(4 * 32 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let mut st = gpu::Staging::new(&g, 1 << 20).unwrap();
    let mut seed = 1u32;
    let xs: Vec<u8> = (0..4 * 8192)
        .flat_map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5).to_le_bytes()
        })
        .collect();
    st.upload(&g, &ar.buffer, x - base, &xs).unwrap();
    // Expert ids of a window of 1..=4 columns: each column takes eight experts, five (then four, four)
    // of them new — 8 / 13 / 17 / 21 distinct, as measured per layer in real rounds (TODO B5: 8 / 12.7 /
    // 17.0 / 20.6). Scattered over the 256 experts; a shared expert has another rank in each column.
    let first = [0u32, 5, 9, 13];
    let id_bytes: Vec<u8> = (0..4usize)
        .flat_map(|list| {
            (0..32u32).flat_map(move |slot| {
                let (col, hit) = (slot / 8, slot % 8);
                let e = if col as usize <= list {
                    first[col as usize] + (hit + col) % 8
                } else {
                    255
                };
                ((e * 37) % 256).to_le_bytes()
            })
        })
        .collect();
    st.upload(&g, &ar.buffer, ids - base, &id_bytes).unwrap();
    st.flush(&g).unwrap();
    let mut b = Bench {
        g: &g,
        mv: MatVec::new(&g).unwrap(),
        x,
        y,
    };
    // Measure exactly the advertised lane and wave sizes. The decoder's four-column
    // overrides would silently change wave32 and reject some narrower LPR probes.
    let env = Shapes {
        wave4: None,
        narrow: [None; 4],
        ..b.mv.shapes
    };
    let skip = std::env::var("MV_SHAPES_SKIP").unwrap_or_default();
    let rejected = |key: String| skip.split(',').any(|s| s == key);
    println!("shapes of this process: {env:?}");
    let s = |v: u32| v.to_string();

    // 1. the skeleton's shapes: lanes per row × workgroup threads × wave size
    let skeleton: [(&str, &str, u64, u32); 9] = [
        ("router", "ffn_gate_inp.weight", 2048, 256),
        ("sh_gate", "ffn_gate_shexp.weight", 2048, 512),
        ("sh_down", "ffn_down_shexp.weight", 512, 2048),
        ("beta_alpha", "ssm_beta_alpha.weight", 2048, 64),
        ("attn_q", "attn_q.weight", 2048, 8192),
        ("attn_k", "attn_k.weight", 2048, 512),
        ("idx_q", "indexer.q_proj.weight", 2048, 512),
        ("idx_k", "indexer.k_proj.weight", 2048, 128),
        ("head", "output.weight", 2048, MAX_ROWS as u32),
    ];
    b.mv.rows_kernels = false;
    b.mv.dense_rows = false;
    for (label, pat, k, rows) in skeleton {
        if !label.contains(&only) {
            continue;
        }
        let ts = layers(&dw, pat);
        let ty = ts[0].ty;
        let units = (k / unit_weights(ty)) as u32;
        let rule = default_lpr(ty, units, rows);
        let name = format!("mv_{}", ty.to_string().to_lowercase());
        for wave in [32u32, 64] {
            for wg in [0u32, 64, 256] {
                for lpr in [4u32, 8, 16, 32] {
                    if lpr > units || (wg == 0 && (lpr != rule || wave != 32)) {
                        continue;
                    }
                    // wg 0 = the shipped rule for the workgroup size, timed with the columns far apart too
                    b.mv.lpr_override = Some(lpr);
                    b.mv.shapes = Shapes {
                        wave,
                        wg: (wg != 0).then_some(wg),
                        ..env
                    };
                    let wgs = if wg == 0 { "rule".to_string() } else { s(wg) };
                    if rejected(format!("{label}:{wave}:{lpr}:{wgs}")) {
                        continue;
                    }
                    let (ls, ws) = (s(lpr), s(wave));
                    let f = |strides| [label, &name, &ls, &wgs, "-", &ws, strides];
                    b.line(f("window"), b.dense(&ts, k, rows, false));
                    if wg == 0 {
                        b.line(f("far"), b.dense(&ts, k, rows, true));
                    }
                }
            }
        }
    }
    b.mv.lpr_override = None;

    // 2. the rows-walking dense kernels: rows per workgroup (× threads) × wave size
    b.mv.dense_rows = true;
    let dense: [(&str, &str, u64, u32); 3] = [
        ("qkvz", "attn_qkv_gate.weight", 2048, 12288),
        ("ssm_out", "ssm_out.weight", 4096, 2048),
        ("attn_out", "attn_output.weight", 4096, 2048),
    ];
    for (label, pat, k, rows) in dense {
        if !label.contains(&only) {
            continue;
        }
        // `attn_qkv_gate` is the GDN projection in the 30 recurrent layers only
        let ts: Vec<_> = (layers(&dw, pat).into_iter())
            .filter(|t| {
                t.ty == if k == 2048 {
                    gguf::GgmlType::Q5_K
                } else {
                    gguf::GgmlType::Q8_0
                }
            })
            .filter(|t| t.dims[1] == rows as u64)
            .collect();
        for wave in [32u32, 64] {
            let shapes: Vec<(u32, u32)> = if k == 2048 {
                vec![(16, 0), (32, 0), (64, 0), (128, 0)]
            } else {
                vec![
                    (8, 128),
                    (16, 128),
                    (32, 128),
                    (8, 256),
                    (16, 256),
                    (32, 256),
                    (64, 256),
                ]
            };
            for (rpg, wg) in shapes {
                if rejected(format!("{label}:{wave}:{rpg}:{wg}")) {
                    continue;
                }
                b.mv.shapes = if k == 2048 {
                    Shapes {
                        wave,
                        mvd_rpg: rpg,
                        ..env
                    }
                } else {
                    Shapes {
                        wave,
                        mvd8: (rpg, wg),
                        ..env
                    }
                };
                let d =
                    b.mv.shapes
                        .dense_rows_kernel(ts[0].ty, k, rows)
                        .expect("MVD is off");
                let wgs = if wg == 0 { "256".to_string() } else { s(wg) };
                let (rs, ws) = (s(rpg), s(wave));
                let f = |strides| [label, d.name, "-", &wgs, &rs, &ws, strides];
                b.line(f("window"), b.dense(&ts, k, rows, false));
                if b.mv.shapes == env {
                    b.line(f("far"), b.dense(&ts, k, rows, true));
                }
            }
        }
    }

    // 3. the routed experts: gate and up in one barrier interval (as in the MoE), then down; with the
    //    shared read (one workgroup serves every column that picked an expert) and without
    b.mv.rows_kernels = true;
    let exps = |pat: &str| -> Vec<&DeviceTensor> { layers(&dw, pat) };
    let (gate, up, down) = (
        exps("ffn_gate_exps.weight"),
        exps("ffn_up_exps.weight"),
        exps("ffn_down_exps.weight"),
    );
    let stride = |t: &DeviceTensor| t.bytes / t.dims[2];
    for wave in [32u32, 64] {
        for dedup in [true, false] {
            let dd = if dedup { "dedup" } else { "slots" };
            for rpg in [8u32, 16, 32, 64] {
                if !"exp_gate_up".contains(&only) || rejected(format!("exp_gate_up:{wave}:{dd}")) {
                    continue;
                }
                b.mv.shapes = Shapes {
                    wave,
                    dedup,
                    mvr_rpg: [rpg, env.mvr_rpg[1]],
                    ..env
                };
                let t: [(f64, f64); 4] = std::array::from_fn(|c| {
                    let cols = c as u32 + 1;
                    let bt = |t: &DeviceTensor| Batch {
                        slots: 8 * cols,
                        expert_cols: cols,
                        ids: ids + 128 * c as u64,
                        w_stride: stride(t),
                        x_stride: 2048,
                        y_stride: 512,
                        x_div: 8,
                        ..Batch::ONE
                    };
                    b.chain(gate.len(), &|r, l| {
                        let (ga, u) = (gate[l], up[l]);
                        b.mv.record_batch(r, ga.ty, ga.addr, 2048, 512, x, y, &bt(ga));
                        b.mv.record_batch(r, u.ty, u.addr, 2048, 512, x, y + 32 * 512 * 4, &bt(u));
                    })
                });
                b.line(
                    [
                        "exp_gate_up",
                        "mvr_iq4_xs",
                        "-",
                        "256",
                        &s(rpg),
                        &s(wave),
                        dd,
                    ],
                    t,
                );
            }
            for rpg in [32u32, 64, 128, 256] {
                if !"exp_down".contains(&only) || rejected(format!("exp_down:{wave}:{dd}")) {
                    continue;
                }
                b.mv.shapes = Shapes {
                    wave,
                    dedup,
                    mvr_rpg: [env.mvr_rpg[0], rpg],
                    ..env
                };
                let t: [(f64, f64); 4] = std::array::from_fn(|c| {
                    let cols = c as u32 + 1;
                    b.chain(down.len(), &|r, l| {
                        let d = down[l];
                        let bt = Batch {
                            slots: 8 * cols,
                            expert_cols: cols,
                            ids: ids + 128 * c as u64,
                            w_stride: stride(d),
                            x_stride: 512,
                            y_stride: 2048,
                            ..Batch::ONE
                        };
                        b.mv.record_batch(r, d.ty, d.addr, 512, 2048, x, y, &bt);
                    })
                });
                b.line(
                    ["exp_down", "mvr_q4_k", "-", "256", &s(rpg), &s(wave), dd],
                    t,
                );
            }
        }
    }
    st.destroy(&g);
    b.mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// The id lists of `mv_shapes` hold what it says: eight distinct experts per column and 8 / 13 / 17 / 21
/// distinct experts over 1..=4 columns (no GPU).
#[test]
fn mv_shapes_ids() {
    let first = [0u32, 5, 9, 13];
    let mut seen = std::collections::BTreeSet::new();
    for (col, want) in [8usize, 13, 17, 21].into_iter().enumerate() {
        let c: std::collections::BTreeSet<u32> = (0..8u32)
            .map(|hit| ((first[col] + (hit + col as u32) % 8) * 37) % 256)
            .collect();
        assert_eq!(c.len(), 8);
        seen.extend(c);
        assert_eq!(seen.len(), want, "{} columns", col + 1);
    }
}
