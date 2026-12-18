//! Kernels alone, for captures (TODO F28; `tools/sqtt_read.py walk`): each test ends on submissions that
//! hold the one kernel and nothing else, with operands of the size the engine gives it.
//!
//! `gdn_delta_chain`  the prefill's GDN delta rule (`pf_gdn_delta`) for one chunk on synthetic inputs, no
//!                    model file. `GDN_TOKENS=2048` tokens of the chunk.
//! `mvr_chain`        the decode window's routed expert mat-vecs on one layer's weights (no model load):
//!                    12 dispatches per submission, each with other experts of the layer, so the weights
//!                    are read cold as in a window (the three tensors are 3 × 142 MB).
//!                    `MVR_ROLE=gate_up|down`, `MVR_COLS=1..4` window columns, `MVR_LAYER=20`;
//!                    `MVR_AHEAD=0|2|4` (TODO K11) is read by the engine, the line prints a hash of the outputs.
//! `cargo test -p engine --release --test trace_chain -- --ignored --nocapture <test>`

use engine::matvec::{Batch, MatVec};
use gguf::Model;
use gpu::{Args, Gpu, Heap, Staging, kernels};

#[repr(C)]
#[derive(Clone, Copy)]
struct DeltaArgs {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    o: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    pad: u32,
}
unsafe impl Args for DeltaArgs {}

fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key).map_or(default, |v| {
        v.parse().unwrap_or_else(|_| panic!("{key} = {v}"))
    })
}

fn noise(n: usize, seed: u32, scale: f32, offset: f32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .flat_map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale + offset).to_le_bytes()
        })
        .collect()
}

fn median(g: &Gpu, c: &gpu::Commands<'_>, per: f64) -> (f64, f64) {
    // CHAIN_REPS=20 timed submissions (2 are enough under a capture, which writes a file for each)
    let mut us: Vec<f64> = (0..env_u32("CHAIN_REPS", 20).max(1))
        .map(|_| g.run(c).unwrap().unwrap().total_us / per)
        .collect();
    us.sort_by(f64::total_cmp);
    (us[us.len() / 2], us[0])
}

#[test]
#[ignore = "needs the GPU"]
fn gdn_delta_chain() {
    let t = env_u32("GDN_TOKENS", 2048) as u64;
    let g = Gpu::new().unwrap();
    let kern = g
        .kernel("pf_gdn_delta", kernels::PF_GDN_DELTA, 32, &[])
        .unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let sizes = [
        32 * 128 * 128 * 4,
        t * 8192 * 4,
        t * 64 * 4,
        256,
        256,
        t * 4096 * 4,
    ];
    let bufs: Vec<_> = sizes
        .iter()
        .map(|&n| g.buffer(Heap::Device, n.next_multiple_of(256)).unwrap())
        .collect();
    // keys and queries of about unit length over 128, small values; a < 0 so that the state decays
    let fill: [(f32, f32); 5] = [(0.0, 0.0), (0.18, 0.0), (2.0, 0.0), (0.5, 0.0), (0.2, -0.5)];
    for (i, &(scale, offset)) in fill.iter().enumerate() {
        let data = noise((sizes[i] / 4) as usize, 11 + i as u32, scale, offset);
        for (j, piece) in data.chunks(32 << 20).enumerate() {
            st.upload(&g, &bufs[i], (j as u64) << 25, piece).unwrap();
            st.flush(&g).unwrap();
        }
    }
    let args = DeltaArgs {
        s: bufs[0].addr,
        qkv: bufs[1].addr,
        ba: bufs[2].addr,
        dt_bias: bufs[3].addr,
        a: bufs[4].addr,
        o: bufs[5].addr,
        n: t as u32,
        ba_stride: 64,
        n_all: t as u32,
        pad: 0,
    };
    g.once(|r| r.dispatch(&kern, [4, 32, 1], &args)).unwrap();
    let mut o = vec![0u8; 4096 * 4];
    g.download(&bufs[5], (t - 1) * 4096 * 4, &mut o).unwrap();
    let last: Vec<f32> = o
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert!(
        last.iter().all(|v| v.is_finite()) && last.iter().any(|v| *v != 0.0),
        "the last token's output is not a set of numbers"
    );
    let mut r = g.record(true).unwrap();
    r.dispatch(&kern, [4, 32, 1], &args);
    r.barrier();
    let c = r.finish().unwrap();
    let (med, min) = median(&g, &c, 1.0);
    println!(
        "pf_gdn_delta: {t} tokens, median {med:.0} us, min {min:.0} us per dispatch = {:.1} ms per chunk of 30 layers",
        med * 30.0 / 1e3
    );
    drop(c);
    for b in bufs {
        g.free(b);
    }
    st.destroy(&g);
    g.destroy_kernel(kern);
}

#[test]
#[ignore = "needs the GPU and the model file"]
fn mvr_chain() {
    let layer = env_u32("MVR_LAYER", 20);
    let cols = env_u32("MVR_COLS", 3);
    assert!((1..=4).contains(&cols), "MVR_COLS = {cols}");
    let role = std::env::var("MVR_ROLE").unwrap_or_else(|_| "gate_up".into());
    assert!(
        matches!(role.as_str(), "gate_up" | "down"),
        "MVR_ROLE = {role}"
    );
    let m = Model::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let mut mv = MatVec::new(&g).unwrap();
    mv.rows_kernels = true;
    println!("shapes of this process: {:?}", mv.shapes);
    // (type, address, bytes per expert) of one layer's expert tensor, uploaded as it is in the file
    let mut tensors = Vec::new();
    let mut upload = |st: &mut Staging, name: &str, k: u64, rows: u64| {
        let name = format!("blk.{layer}.{name}.weight");
        let t = m
            .tensor(&name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        assert_eq!((t.dims[0], t.dims[1], t.dims[2]), (k, rows, 256));
        let stride = t.ty.row_bytes(k) * rows;
        let buf = g
            .buffer(Heap::Device, (stride * 256).next_multiple_of(256))
            .unwrap();
        st.upload(&g, &buf, 0, m.rows(t, 0, 256 * rows)).unwrap();
        st.flush(&g).unwrap();
        let out = (t.ty, buf.addr, stride);
        tensors.push(buf);
        out
    };
    const CHAIN: u32 = 12;
    let xy = g
        .buffer(
            Heap::Device,
            (4 * 8192 * 4 + 2 * 32 * 2048 * 4 + 4096) as u64,
        )
        .unwrap();
    let ids = g.buffer(Heap::Device, 4096).unwrap();
    st.upload(&g, &xy, 0, &noise(4 * 8192, 1, 1.0, 0.0))
        .unwrap();
    // dispatch d: eight experts per column, 8 / 13 / 17 / 21 distinct over 1..=4 columns (TODO B5), and
    // other experts of the layer in every dispatch of the chain
    let first = [0u32, 5, 9, 13];
    let id_bytes: Vec<u8> = (0..CHAIN)
        .flat_map(|d| {
            (0..32u32).flat_map(move |slot| {
                let (col, hit) = (slot / 8, slot % 8);
                let e = if col < cols {
                    (d * 21 + first[col as usize] + (hit + col) % 8) % 256
                } else {
                    255
                };
                e.to_le_bytes()
            })
        })
        .collect();
    st.upload(&g, &ids, 0, &id_bytes).unwrap();
    st.flush(&g).unwrap();
    let (x, y) = (xy.addr, xy.addr + 4 * 8192 * 4);
    let bt = |d: u32, stride: u64, x_stride: u32, y_stride: u32, x_div: u32| Batch {
        slots: 8 * cols,
        expert_cols: cols,
        ids: ids.addr + 128 * d as u64,
        w_stride: stride,
        x_stride,
        y_stride,
        x_div,
        ..Batch::ONE
    };
    let mut r = g.record(true).unwrap();
    let what = if role == "gate_up" {
        let ga = upload(&mut st, "ffn_gate_exps", 2048, 512);
        let up = upload(&mut st, "ffn_up_exps", 2048, 512);
        for d in 0..CHAIN {
            mv.record_batch(
                &mut r,
                ga.0,
                ga.1,
                2048,
                512,
                x,
                y,
                &bt(d, ga.2, 2048, 512, 8),
            );
            mv.record_batch(
                &mut r,
                up.0,
                up.1,
                2048,
                512,
                x,
                y + 32 * 512 * 4,
                &bt(d, up.2, 2048, 512, 8),
            );
            r.barrier();
        }
        format!("gate + up ({:?})", ga.0)
    } else {
        let dn = upload(&mut st, "ffn_down_exps", 512, 2048);
        for d in 0..CHAIN {
            mv.record_batch(
                &mut r,
                dn.0,
                dn.1,
                512,
                2048,
                x,
                y,
                &bt(d, dn.2, 512, 2048, 1),
            );
            r.barrier();
        }
        format!("down ({:?})", dn.0)
    };
    let c = r.finish().unwrap();
    // every output of the chain's last dispatch as one number, to compare forms across processes
    // (`MVR_AHEAD`, TODO K11): the same bits give the same hash
    g.run(&c).unwrap();
    let floats = 8 * cols as usize * if role == "gate_up" { 512 } else { 2048 };
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for part in 0..if role == "gate_up" { 2u64 } else { 1 } {
        let mut out = vec![0u8; floats * 4];
        g.download(&xy, 4 * 8192 * 4 + part * 32 * 512 * 4, &mut out)
            .unwrap();
        for b in out {
            hash = (hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let (med, min) = median(&g, &c, CHAIN as f64);
    println!(
        "mvr_chain layer {layer}: {what}, {cols} column(s), MVR_AHEAD={}: median {med:.1} us, min {min:.1} us per layer, outputs {hash:016x}",
        engine::matvec::mvr_ahead()
    );
    drop(c);
    for b in tensors {
        g.free(b);
    }
    g.free(xy);
    g.free(ids);
    st.destroy(&g);
    mv.destroy(&g);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ChunkArgs {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    o: u64,
    scr: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    pad: u32,
}
unsafe impl Args for ChunkArgs {}

/// TODO F21: the GDN delta rule in chunks of 64 tokens on matrix products (`xp_gdn_chunk.comp`, f16
/// operands) against the sequential kernel (`pf_gdn_delta`), on the same synthetic chunk and the same
/// non-zero state: outputs and final state compared (the chunked form is another number format: its
/// distance is printed and bounded, not zero), then both timed. `GDN_TOKENS=2048`, `GDN_LIVE` = tokens
/// that advance the state (default all), `GDN_A` = strength of the decay.
/// `GDN_PREP=1` selects the D3 16-token precomputed inverse instead.
#[test]
#[ignore = "needs the GPU"]
fn gdn_chunk_chain() {
    let t = env_u32("GDN_TOKENS", 2048) as u64;
    assert_eq!(t % 64, 0);
    let live = env_u32("GDN_LIVE", t as u32);
    assert!(live > 0 && u64::from(live) <= t);
    let prep = env_u32("GDN_PREP", 0) == 1;
    let width = if prep { 16 } else { 64 };
    let ns = t / width;
    let (name, shader, grids, scr_bytes) = if prep {
        // Per chunk, 16 pairs of K,Q and 32 sets of T,P and three gate vectors.
        (
            "xp_gdn_prep",
            kernels::XP_GDN_PREP,
            vec![[32, ns as u32, 1], [8, 32, 1]],
            ns * (16 * 8192 + 32 * 1216),
        )
    } else {
        (
            "xp_gdn_chunk",
            kernels::XP_GDN_CHUNK,
            vec![
                [128, 1, 1],
                [16, ns as u32, 1],
                [32, ns as u32, 1],
                [2, 32, 1],
            ],
            ns * 2_883_584 + 1_048_576,
        )
    };
    println!("{name}: {scr_bytes} scratch bytes");
    let g = Gpu::new().unwrap();
    let seq = g
        .kernel("pf_gdn_delta", kernels::PF_GDN_DELTA, 32, &[])
        .unwrap();
    let ck: Vec<gpu::Kernel> = (0..grids.len() as u32)
        .map(|st| g.kernel(name, shader, 32, &[st]).unwrap())
        .collect();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    // state (two copies), qkv, ba, dt_bias, a, o (two), scratch
    let sizes = [
        32 * 128 * 128 * 4,
        32 * 128 * 128 * 4,
        t * 8192 * 4,
        t * 64 * 4,
        256,
        256,
        t * 4096 * 4,
        t * 4096 * 4,
        scr_bytes,
    ];
    let bufs: Vec<_> = sizes
        .iter()
        .map(|&n| g.buffer(Heap::Device, n.next_multiple_of(256)).unwrap())
        .collect();
    let put = |st: &mut Staging, b: &gpu::Buffer, data: &[u8]| {
        for (j, piece) in data.chunks(32 << 20).enumerate() {
            st.upload(&g, b, (j as u64) << 25, piece).unwrap();
            st.flush(&g).unwrap();
        }
    };
    // keys and queries of about unit length over 128, small values, a state that is not zero
    let s0 = noise(32 * 128 * 128, 3, 0.1, 0.0);
    put(&mut st, &bufs[0], &s0);
    put(&mut st, &bufs[1], &s0);
    put(
        &mut st,
        &bufs[2],
        &noise((t * 8192) as usize, 12, 0.18, 0.0),
    );
    put(&mut st, &bufs[3], &noise((t * 64) as usize, 13, 2.0, 0.0));
    put(&mut st, &bufs[4], &noise(64, 14, 0.5, 0.0));
    // `GDN_A`: mean of the per-head factor a of the log decay (−0.5: a state that decays by e^-30 or so
    // over 64 tokens; the model reaches e^-5953, where the accumulated decay is zero in any float)
    let a_mean: f32 = std::env::var("GDN_A").map_or(-0.5, |v| v.parse().unwrap());
    put(&mut st, &bufs[5], &noise(64, 15, 0.2, a_mean));
    let sargs = DeltaArgs {
        s: bufs[0].addr,
        qkv: bufs[2].addr,
        ba: bufs[3].addr,
        dt_bias: bufs[4].addr,
        a: bufs[5].addr,
        o: bufs[6].addr,
        n: live,
        ba_stride: 64,
        n_all: t as u32,
        pad: 0,
    };
    let cargs = ChunkArgs {
        s: bufs[1].addr,
        qkv: bufs[2].addr,
        ba: bufs[3].addr,
        dt_bias: bufs[4].addr,
        a: bufs[5].addr,
        o: bufs[7].addr,
        scr: bufs[8].addr,
        n: live,
        ba_stride: 64,
        n_all: t as u32,
        pad: 0,
    };
    let chunked = |r: &mut gpu::Recorder<'_>| {
        for (stage, &grid) in grids.iter().enumerate() {
            r.dispatch(&ck[stage], grid, &cargs);
            r.barrier();
        }
    };
    g.once(|r| {
        r.fill(&bufs[6], 0, bufs[6].size, 0x7fc0_0000);
        r.fill(&bufs[7], 0, bufs[7].size, 0x7fc0_0000);
        r.barrier();
        r.dispatch(&seq, [4, 32, 1], &sargs);
        chunked(r);
    })
    .unwrap();
    let read = |b: &gpu::Buffer, n: u64| -> Vec<f32> {
        let mut raw = vec![0u8; (n * 4) as usize];
        g.download(b, 0, &mut raw).unwrap();
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let rel = |a: &[f32], b: &[f32]| {
        let (mut d, mut n) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            d += (*x as f64 - *y as f64).powi(2);
            n += (*y as f64).powi(2);
        }
        (d / n).sqrt()
    };
    let (os, oc) = (read(&bufs[6], t * 4096), read(&bufs[7], t * 4096));
    let (ss, sc) = (
        read(&bufs[0], 32 * 128 * 128),
        read(&bufs[1], 32 * 128 * 128),
    );
    assert!(
        oc.iter().chain(&sc).all(|v| v.is_finite()),
        "the chunked form wrote something that is not a number"
    );
    let lo = (live as usize) * 4096;
    let (eo, es) = (rel(&oc[..lo], &os[..lo]), rel(&sc, &ss));
    let stride = width as usize * 4096;
    let per: Vec<String> = (0..ns.min(4) as usize)
        .map(|c| {
            format!(
                "{:.1e}",
                rel(
                    &oc[c * stride..(c + 1) * stride],
                    &os[c * stride..(c + 1) * stride]
                )
            )
        })
        .collect();
    println!(
        "gdn_chunk: {t} tokens ({live} live), a = {a_mean}: chunked against sequential, relative L2: outputs {eo:.2e} (first chunks {}), final state {es:.2e}; padding outputs zero: {}",
        per.join(" "),
        oc[lo..].iter().all(|v| *v == 0.0)
    );
    assert!(oc[lo..].iter().all(|v| *v == 0.0), "nonzero padding");
    assert!(eo < 5e-3 && es < 5e-3, "outputs {eo:e}, state {es:e}");
    let time = |f: &dyn Fn(&mut gpu::Recorder<'_>)| {
        let mut r = g.record(true).unwrap();
        f(&mut r);
        let c = r.finish().unwrap();
        median(&g, &c, 1.0)
    };
    let (sm, s_min) = time(&|r| {
        r.dispatch(&seq, [4, 32, 1], &sargs);
        r.barrier();
    });
    let (cm, c_min) = time(&chunked);
    println!(
        "gdn_chunk: sequential median {sm:.0} us (min {s_min:.0}), chunked {cm:.0} us (min {c_min:.0}) per layer = {:.1} against {:.1} ms per prefill chunk of 30 layers",
        cm * 30.0 / 1e3,
        sm * 30.0 / 1e3
    );
    // the stages of the chunked form, each alone
    for (stage, &grid) in grids.iter().enumerate() {
        let (m, _) = time(&|r| {
            r.dispatch(&ck[stage], grid, &cargs);
            r.barrier();
        });
        println!("gdn_chunk:   stage {stage}: {m:.0} us");
    }
    for b in bufs {
        g.free(b);
    }
    st.destroy(&g);
    g.destroy_kernel(seq);
    for k in ck {
        g.destroy_kernel(k);
    }
}
