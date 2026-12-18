//! GPU mat-vec vs the CPU reference on real weights, every (type, K) combination of the model.
//! `cargo test -p engine --release --test matvec -- --ignored --nocapture`

use engine::matvec::{MatVec, reference};
use gguf::Model;
use gpu::{Gpu, Heap, Staging};

/// Max allowed |gpu − ref| / Σ|w·x| per row.
const TOL: f64 = 2e-6;

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

#[test]
#[ignore = "needs the GPU"]
fn matvec_all_types() {
    let m = Model::open(gguf::locate::model_path()).unwrap();
    // first tensor of every (type, K) pair among the matrices of shard 1
    let mut cases: Vec<&gguf::TensorInfo> = Vec::new();
    for t in m.tensors() {
        if t.shard != 0 || t.dims.len() < 2 || t.name.contains("conv1d") {
            continue;
        }
        if !cases.iter().any(|c| c.ty == t.ty && c.dims[0] == t.dims[0]) {
            cases.push(t);
        }
    }
    let g = Gpu::new().unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let mut worst = 0f64;
    println!(
        "{:<34} {:>7} {:>6} {:>7} {:>10} {:>9} {:>8} {:>7} {:>8} {:>7}",
        "tensor", "type", "K", "rows", "max err", "bytes", "hot us", "GB/s", "cold us", "GB/s"
    );
    for t in cases {
        let k = t.dims[0];
        // 3-D expert tensors: one expert (index 7); 2-D: all rows
        let (r0, rows) = if t.dims.len() == 3 {
            (7 * t.dims[1], t.dims[1])
        } else {
            (0, t.n_rows())
        };
        let rb = t.ty.row_bytes(k);
        let bytes = rb * rows;
        let wbuf = g.buffer(Heap::Device, bytes.next_multiple_of(256)).unwrap();
        st.upload(&g, &wbuf, 0, m.rows(t, r0, rows)).unwrap();
        let x: Vec<f32> = (0..k)
            .map(|i| {
                let h = (i as u32).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
                (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect();
        let xbuf = g.buffer(Heap::Device, k * 4).unwrap();
        let ybuf = g.buffer(Heap::Device, rows * 4).unwrap();
        st.upload(&g, &xbuf, 0, as_bytes(&x)).unwrap();
        st.flush(&g).unwrap();
        let mut r = g.record(true).unwrap();
        r.fill(&ybuf, 0, rows * 4, 0x7fc0_0000); // NaN: unwritten rows fail the check
        r.barrier();
        mv.record(
            &mut r,
            t.ty,
            wbuf.addr,
            k,
            rows as u32,
            xbuf.addr,
            ybuf.addr,
        );
        let c = r.finish().unwrap();
        g.run(&c).unwrap();
        let mut y = vec![0f32; rows as usize];
        g.download(&ybuf, 0, unsafe {
            std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 4)
        })
        .unwrap();
        let (want, abs) = reference(&m, t, r0, rows, &x);
        let mut err = 0f64;
        for i in 0..rows as usize {
            let e = (y[i] as f64 - want[i]).abs() / abs[i].max(1e-30);
            assert!(
                e.is_finite(),
                "{} row {i}: gpu {} ref {}",
                t.name,
                y[i],
                want[i]
            );
            err = err.max(e);
        }
        // timing: replay, median of 15 (the time of the mat-vec dispatch alone)
        for _ in 0..5 {
            g.run(&c).unwrap();
        }
        let mut us: Vec<f64> = (0..15)
            .map(|_| g.run(&c).unwrap().unwrap().each[1].1)
            .collect();
        us.sort_by(f64::total_cmp);
        // cold: N copies (> 3× the 96 MB Infinity Cache in total), one dependent dispatch each
        let stride = bytes.next_multiple_of(256);
        let copies = (320_000_000 / stride).clamp(1, 512);
        let big = g.buffer(Heap::Device, copies * stride).unwrap();
        let mut r = g.record(true).unwrap();
        for i in 0..copies {
            r.copy(&wbuf, 0, &big, i * stride, bytes);
        }
        r.barrier();
        for i in 0..copies {
            mv.record(
                &mut r,
                t.ty,
                big.addr + i * stride,
                k,
                rows as u32,
                xbuf.addr,
                ybuf.addr,
            );
            r.barrier();
        }
        let cold = r.finish().unwrap();
        g.run(&cold).unwrap();
        let mut cus: Vec<f64> = (0..5)
            .map(|_| {
                let tm = g.run(&cold).unwrap().unwrap();
                tm.each[copies as usize..].iter().map(|e| e.1).sum::<f64>() / copies as f64
            })
            .collect();
        cus.sort_by(f64::total_cmp);
        g.free(big);
        println!(
            "{:<34} {:>7} {:>6} {:>7} {:>10.2e} {:>9} {:>8.1} {:>7.0} {:>8.1} {:>7.0}",
            t.name,
            t.ty.name(),
            k,
            rows,
            err,
            bytes,
            us[7],
            bytes as f64 / us[7] / 1e3,
            cus[2],
            bytes as f64 / cus[2] / 1e3
        );
        worst = worst.max(err);
        assert!(err <= TOL, "{}: error {err:.2e} > {TOL:e}", t.name);
        for b in [wbuf, xbuf, ybuf] {
            g.free(b);
        }
    }
    println!("worst relative error {worst:.2e} (tolerance {TOL:e})");
    st.destroy(&g);
    mv.destroy(&g);
}

/// Shape sweep (TODO 5.5 / 5.7): span-timed chains over the real weights of every layer (cold cache:
/// the chain reads more than the 96 MB Infinity Cache), for each lanes-per-row choice.
/// `cargo test -p engine --release --test matvec mv_sweep -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn mv_sweep() {
    use engine::weights::load;
    use gpu::Heap;
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = gpu::Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let mut mv = engine::matvec::MatVec::new(&g).unwrap();
    let mut ar = g.arena(Heap::Device, 1 << 20).unwrap();
    let x = ar.alloc(8192 * 4).unwrap().addr;
    let y = ar.alloc(16384 * 4).unwrap().addr;
    g.once(|r| r.fill(&ar.buffer, 0, ar.buffer.size, 0))
        .unwrap();
    // (label, tensor name pattern, K, rows)
    let shapes: [(&str, &str, u64, u32); 4] = [
        ("GDN qkvz", "attn_qkv_gate.weight", 2048, 12288),
        ("GDN out", "ssm_out.weight", 4096, 2048),
        ("attn q", "attn_q.weight", 2048, 8192),
        ("shared up", "ffn_up_shexp.weight", 2048, 512),
    ];
    for (label, pat, k, rows) in shapes {
        let ts: Vec<_> = (0..40)
            .filter_map(|il| dw.get(&format!("blk.{il}.{pat}")))
            .collect();
        let bytes: u64 = ts.iter().map(|t| t.bytes).sum::<u64>() / ts.len() as u64;
        let units = k / engine::matvec::unit_weights(ts[0].ty);
        for lpr in [4u32, 8, 16, 32].into_iter().filter(|&l| l as u64 <= units) {
            mv.lpr_override = Some(lpr);
            let mut rec = g.record_span().unwrap();
            for _ in 0..3 {
                for t in &ts {
                    mv.record(&mut rec, t.ty, t.addr, k, rows, x, y);
                    rec.barrier();
                }
            }
            let c = rec.finish().unwrap();
            let mut v: Vec<f64> = (0..5)
                .map(|_| g.run(&c).unwrap().unwrap().total_us)
                .collect();
            v.sort_by(f64::total_cmp);
            let per = v[2] / (3 * ts.len()) as f64;
            println!(
                "{label:<10} {} {:>5.1} MB  LPR {lpr:>2}: {per:6.2} us  {:5.0} GB/s",
                ts[0].ty,
                bytes as f64 / 1e6,
                bytes as f64 / per / 1e3
            );
        }
    }
    mv.lpr_override = None;
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// Exercise the unrolled Q8_0 path (the 4096-wide tensor in mv_cols has too few units
/// per lane). Grid Y indexes two matrices, grid Z selects columns with padded strides.
/// Small integer products make every sum exact, including the CPU expectation.
#[test]
#[ignore = "needs the GPU"]
fn mv_unrolled_slots() {
    use engine::matvec::Batch;
    const K: u32 = 8192;
    const ROWS: u32 = 5;
    let g = Gpu::new().unwrap();
    let mv = MatVec::new(&g).unwrap();
    let ty = gguf::GgmlType::Q8_0;
    let bt = Batch {
        slots: 2,
        w_stride: ty.row_bytes(K.into()) * u64::from(ROWS),
        x_stride: K + 4,
        y_stride: ROWS + 2,
        ..Batch::cols(4, 2 * (K + 4), 2 * (ROWS + 2))
    };
    let mut weights = Vec::new();
    for row in 1..=bt.slots * ROWS {
        for _ in 0..K / 32 {
            weights.extend(0x3c00_u16.to_le_bytes()); // scale 1.0 in f16
            weights.extend([row as u8; 32]);
        }
    }
    let mut xs = vec![0f32; (bt.cols * bt.x_col) as usize];
    let mut want = vec![0f32; (bt.cols * bt.y_col) as usize];
    for c in 0..bt.cols {
        for b in 0..bt.slots {
            let value = (1 + c * bt.slots + b) as f32;
            let x = (c * bt.x_col + b * bt.x_stride) as usize;
            xs[x..x + K as usize].fill(value);
            for row in 0..ROWS {
                let y = (c * bt.y_col + b * bt.y_stride + row) as usize;
                want[y] = value * K as f32 * (1 + b * ROWS + row) as f32;
            }
        }
    }
    let mut ar = g.arena(Heap::Bar, 1 << 20).unwrap();
    let w = ar.alloc(weights.len() as u64).unwrap().addr;
    let x = ar.alloc(as_bytes(&xs).len() as u64).unwrap().addr;
    let y = ar.alloc(as_bytes(&want).len() as u64).unwrap().addr;
    let base = ar.buffer.addr;
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    st.upload(&g, &ar.buffer, w - base, &weights).unwrap();
    st.upload(&g, &ar.buffer, x - base, as_bytes(&xs)).unwrap();
    st.flush(&g).unwrap();
    let mut out = vec![0; as_bytes(&want).len()];
    let mut rec = g.record(false).unwrap();
    rec.fill(&ar.buffer, y - base, out.len() as u64, 0);
    rec.barrier();
    mv.record_batch(&mut rec, ty, w, K.into(), ROWS, x, y, &bt);
    rec.barrier_host();
    g.run(&rec.finish().unwrap()).unwrap();
    g.download(&ar.buffer, y - base, &mut out).unwrap();
    assert_eq!(out, as_bytes(&want));
    // Exercise rounding as well as addressing. Compare with the real single-column
    // reduction on this driver, including both slots and the padding between them.
    for (i, v) in xs.iter_mut().enumerate() {
        *v = ((i * 137 % 1009) as f32 - 504.0) / 37.0;
    }
    st.upload(&g, &ar.buffer, x - base, as_bytes(&xs)).unwrap();
    st.flush(&g).unwrap();
    let mut read = |columns| {
        let mut rec = g.record(false).unwrap();
        rec.fill(&ar.buffer, y - base, out.len() as u64, 0);
        rec.barrier();
        for c in 0..bt.cols / columns {
            mv.record_batch(
                &mut rec,
                ty,
                w,
                K.into(),
                ROWS,
                x + 4 * u64::from(c * bt.x_col),
                y + 4 * u64::from(c * bt.y_col),
                &Batch {
                    cols: columns,
                    ..bt
                },
            );
        }
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
        g.download(&ar.buffer, y - base, &mut out).unwrap();
        out.clone()
    };
    assert_eq!(read(bt.cols), read(1));
    st.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
}

/// Multi-column mat-vec (TODO 6.3): for one tensor of every type, 2–4 columns at once must equal
/// single-column calls bit for bit; then span-timed chains of 1..4 columns on large shapes (cold).
/// `cargo test -p engine --release --test matvec mv_cols -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn mv_cols() {
    use engine::matvec::Batch;
    use engine::weights::load;
    use gpu::Heap;
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = gpu::Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    // the column property belongs to the skeleton (the rows-walking expert kernels take one column)
    let mut mv = engine::matvec::MatVec::new(&g).unwrap();
    mv.rows_kernels = false;
    mv.dense_rows = false;
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let x = ar.alloc(4 * 8192 * 4).unwrap().addr;
    let y1 = ar.alloc(4 * 16384 * 4).unwrap().addr;
    let y4 = ar.alloc(4 * 16384 * 4).unwrap().addr;
    let ids = ar.alloc(32 * 4).unwrap().addr;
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
    st.flush(&g).unwrap();
    let read = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, a - base, &mut b).unwrap();
        b
    };
    for name in [
        "blk.3.ffn_gate_inp.weight",
        "blk.1.ple_key.weight",
        "blk.0.ssm_out.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.weight",
    ] {
        let t = dw.get(name).unwrap();
        let (k, rows) = (t.dims[0], t.dims[1].min(16384) as u32);
        let k32 = k as u32;
        for c in 0..4u32 {
            mv_one(
                &g,
                &mv,
                t.ty,
                t.addr,
                k,
                rows,
                x + 4 * (c * k32) as u64,
                y1 + 4 * (c * 16384) as u64,
            );
        }
        let a = read(y1, 4 * 16384);
        for cols in 2..=4 {
            let mut rec = g.record(false).unwrap();
            rec.fill(&ar.buffer, y4 - base, 4 * 16384 * 4, 0x7fc0_0000);
            rec.barrier();
            mv.record_batch(
                &mut rec,
                t.ty,
                t.addr,
                k,
                rows,
                x,
                y4,
                &Batch::cols(cols, k32, 16384),
            );
            rec.barrier_host();
            g.run(&rec.finish().unwrap()).unwrap();
            let b = read(y4, 4 * 16384);
            for c in 0..cols as usize {
                let start = c * 16384 * 4;
                let end = start + rows as usize * 4;
                if let Some(row) = a[start..end]
                    .chunks_exact(4)
                    .zip(b[start..end].chunks_exact(4))
                    .position(|(one, many)| one != many)
                {
                    panic!(
                        "{name} {} K {k}, {cols} columns: column {c}, row {row} differs from a single call",
                        t.ty
                    );
                }
            }
            println!(
                "{name:<30} {} K {k} rows {rows}: {cols} columns bit-identical to 1-column calls",
                t.ty
            );
        }
    }
    // The rows-walking dense kernels (TODO K2: `mvd_q5_k`, `mvd_q8_0`): 2, 3 and 4 columns at once must
    // equal their own 1-column calls bit for bit. Against the skeleton only
    // the last bits may differ (the two forms sum in different orders).
    for name in [
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.3.attn_output.weight",
    ] {
        let t = dw.get(name).unwrap();
        if engine::matvec::dense_rows_kernel(t.ty, t.dims[0], t.dims[1] as u32).is_none() {
            println!("{name}: no rows kernel in this run");
            continue;
        }
        mv.dense_rows = false;
        let (k, rows) = (t.dims[0], t.dims[1] as u32);
        let (k32, n) = (k as u32, rows as usize * 4);
        let one = |mv: &engine::matvec::MatVec| {
            for c in 0..4u32 {
                let (xc, yc) = (x + 4 * (c * k32) as u64, y1 + 4 * (c * 16384) as u64);
                mv_one(&g, mv, t.ty, t.addr, k, rows, xc, yc);
            }
            read(y1, 4 * 16384)
        };
        let skel = one(&mv);
        mv.dense_rows = true;
        let a = one(&mv);
        let f = |v: &[u8]| f32::from_le_bytes(v.try_into().unwrap());
        let (mut dmax, mut ymax) = (0f32, 0f32);
        for (p, q) in a.chunks(4).zip(skel.chunks(4)) {
            dmax = dmax.max((f(p) - f(q)).abs());
            ymax = ymax.max(f(q).abs());
        }
        println!("{name}: rows kernel against the skeleton, max |d| {dmax:e} (max |y| {ymax:e})");
        assert!(
            dmax <= 1e-5 * ymax,
            "{name}: rows kernel far from the skeleton"
        );
        for cols in 2..=4u32 {
            let mut rec = g.record(false).unwrap();
            rec.fill(&ar.buffer, y4 - base, 4 * 16384 * 4, 0x7fc0_0000);
            rec.barrier();
            let bt = Batch::cols(cols, k32, 16384);
            mv.record_batch(&mut rec, t.ty, t.addr, k, rows, x, y4, &bt);
            rec.barrier_host();
            g.run(&rec.finish().unwrap()).unwrap();
            let b = read(y4, 4 * 16384);
            let bad: Vec<usize> = (0..cols as usize)
                .map(|c| {
                    let o = c * 16384 * 4;
                    (a[o..o + n].chunks(4).zip(b[o..o + n].chunks(4)))
                        .filter(|(p, q)| p != q)
                        .count()
                })
                .collect();
            println!(
                "{name} rows kernel, {cols} columns: rows that differ from 1-column calls {bad:?}"
            );
            assert!(bad.iter().all(|&d| d == 0), "{name}, {cols} columns");
        }
    }
    mv.dense_rows = false;
    // Mix shared and unique experts, changing the hit rank between columns.
    // Compare every output slot with the same row kernel run independently.
    let hits: Vec<u8> = (0..32u32)
        .flat_map(|slot| {
            let rank = (slot % 8 + slot / 8) % 8;
            (if rank < 4 {
                rank
            } else {
                8 * (1 + slot / 8) + rank
            })
            .to_le_bytes()
        })
        .collect();
    st.upload(&g, &ar.buffer, ids - base, &hits).unwrap();
    st.flush(&g).unwrap();
    mv.rows_kernels = true;
    // the shared read is off by default since TODO K6: this part is what keeps it checked
    mv.shapes.dedup = true;
    for (name, x_div) in [("ffn_gate_exps", 8), ("ffn_down_exps", 1)] {
        let t = dw.get(&format!("blk.0.{name}.weight")).unwrap();
        let k = t.dims[0];
        let rows = t.dims[1] as u32;
        for cols in 2..=4 {
            let bt = Batch {
                slots: cols * 8,
                ids,
                w_stride: t.bytes / t.dims[2],
                x_stride: k as u32,
                x_div,
                y_stride: rows,
                ..Batch::ONE
            };
            let mut rec = g.record(false).unwrap();
            mv.record_batch(&mut rec, t.ty, t.addr, k, rows, x, y1, &bt);
            mv.record_batch(
                &mut rec,
                t.ty,
                t.addr,
                k,
                rows,
                x,
                y4,
                &Batch {
                    expert_cols: cols,
                    ..bt
                },
            );
            rec.barrier_host();
            g.run(&rec.finish().unwrap()).unwrap();
            let n = (bt.slots * rows) as usize;
            let (a, b) = (read(y1, n), read(y4, n));
            let f = |v: &[u8]| f32::from_le_bytes(v.try_into().unwrap());
            let mut bad = 0;
            for slot in 0..bt.slots as usize {
                let o = slot * rows as usize * 4;
                let d: Vec<(f32, f32)> = (a[o..o + rows as usize * 4].chunks(4))
                    .zip(b[o..o + rows as usize * 4].chunks(4))
                    .filter(|(p, q)| p != q)
                    .map(|(p, q)| (f(p), f(q)))
                    .collect();
                if let Some(&(p, q)) = d.first() {
                    let id = u32::from_le_bytes(hits[4 * slot..4 * slot + 4].try_into().unwrap());
                    let max = d.iter().map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
                    println!(
                        "{name}, {cols} columns: slot {slot} (expert {id}) {} of {rows} rows differ, \
                         first {p:e} / {q:e}, max |d| {max:e}",
                        d.len()
                    );
                    bad += 1;
                }
            }
            assert_eq!(
                bad, 0,
                "{name}, {cols} columns: slots that differ from the 1-column kernel"
            );
        }
    }
    mv.rows_kernels = false;
    mv.shapes.dedup = engine::matvec::Shapes::from_env().dedup;
    // timing: chains over all layers, 1..4 columns
    // yd must hold 4 columns of the largest case (LM head: 248320 rows, y_col = rows); a 4 · 16384 buffer
    // let the LM-head rows write past the arena and fault the GPU (ring hang, full reset)
    const MAX_ROWS: u64 = 248320;
    // experiments: MV_LPR=4|8|16|32 forces the lanes per row, MV_HOT=1 repeats one matrix (cache-hot)
    mv.lpr_override = std::env::var("MV_LPR").ok().map(|v| v.parse().unwrap());
    let hot = std::env::var("MV_HOT").is_ok();
    // MV_COLS_MAX=N times 1 ..= N columns (TODO C5: what a wider window's mat-vecs would cost; the
    // decoder stops at 4)
    let max_cols: u32 = std::env::var("MV_COLS_MAX").map_or(4, |v| v.parse().unwrap());
    let mut ar2 = g
        .arena(
            Heap::Device,
            (max_cols as u64 * (8192 + MAX_ROWS) * 4 + (1 << 20)).max(8 << 20),
        )
        .unwrap();
    let xd = ar2.alloc(max_cols as u64 * 8192 * 4).unwrap().addr;
    let yd = ar2.alloc(max_cols as u64 * MAX_ROWS * 4).unwrap().addr;
    // MV_SWEEP=1: every dense shape of the window step × lanes per row (0 = the default rule)
    let sweep = std::env::var("MV_SWEEP").is_ok();
    let shapes: &[(&str, &str, u64, u32)] = if sweep || max_cols > 4 {
        &[
            ("router F32", "ffn_gate_inp.weight", 2048, 256),
            ("sh gate Q8", "ffn_gate_shexp.weight", 2048, 512),
            ("sh down Q8", "ffn_down_shexp.weight", 512, 2048),
            ("ssm_out Q8", "ssm_out.weight", 4096, 2048),
            ("beta_alpha", "ssm_beta_alpha.weight", 2048, 64),
            ("qkvz Q5_K", "attn_qkv_gate.weight", 2048, 12288),
            ("attn_q", "attn_q.weight", 2048, 8192),
            ("attn_k", "attn_k.weight", 2048, 512),
            ("attn_out", "attn_output.weight", 4096, 2048),
            ("idx q BF16", "indexer.q_proj.weight", 2048, 512),
            ("LM head", "", 2048, 248320),
        ]
    } else {
        &[
            ("GDN qkvz", "attn_qkv_gate.weight", 2048, 12288),
            ("GDN out", "ssm_out.weight", 4096, 2048),
            ("attn_out", "attn_output.weight", 4096, 2048),
            ("LM head", "", 2048, 248320),
        ]
    };
    let lprs: Vec<u32> = match (sweep, mv.lpr_override) {
        (true, _) => vec![0, 4, 8, 16, 32],
        (false, Some(l)) => vec![l],
        (false, None) => vec![0],
    };
    for &(label, pat, k, rows) in shapes {
        let ts: Vec<_> = if pat.is_empty() {
            vec![dw.get("output.weight").unwrap()]
        } else {
            (0..40)
                .filter_map(|il| dw.get(&format!("blk.{il}.{pat}")))
                .collect()
        };
        let ts = if hot { ts[..1].to_vec() } else { ts };
        assert!(
            rows as u64 <= MAX_ROWS && k <= 8192,
            "{label}: yd/xd too small"
        );
        // the rows-walking form of a shape that has one (`mvd_*`, columns ≤ 4) after the skeleton's lines
        let has_rows =
            engine::matvec::dense_rows_kernel(ts[0].ty, k, rows).is_some() && max_cols <= 4;
        let forms: Vec<(u32, bool)> = (lprs.iter().map(|&l| (l, false)))
            .chain(has_rows.then_some((0, true)))
            .collect();
        for &(lpr, dense) in &forms {
            let units = (k / engine::matvec::unit_weights(ts[0].ty)) as u32;
            if lpr > units {
                continue;
            }
            mv.lpr_override = (lpr != 0).then_some(lpr);
            mv.dense_rows = dense;
            let mut line = format!("{label:<10} {:<6} lpr {lpr:>2}", ts[0].ty.to_string());
            if dense {
                line = format!("{label:<10} {:<6} rows  ", ts[0].ty.to_string());
            }
            for cols in (1..=max_cols).filter(|&c| c <= 8 || c == max_cols) {
                let mut rec = g.record_span().unwrap();
                for _ in 0..3 {
                    for t in &ts {
                        mv.record_batch(
                            &mut rec,
                            t.ty,
                            t.addr,
                            k,
                            rows,
                            xd,
                            yd,
                            &Batch::cols(cols, 8192, MAX_ROWS as u32),
                        );
                        rec.barrier();
                    }
                }
                let c = rec.finish().unwrap();
                // minimum of 25 runs: the desktop shares the card, medians of 5 moved by ±30 %
                let mut v: Vec<f64> = (0..25)
                    .map(|_| g.run(&c).unwrap().unwrap().total_us)
                    .collect();
                v.sort_by(f64::total_cmp);
                line += &format!(
                    "  {cols} col: {:7.2} (med {:7.2})",
                    v[0] / (3 * ts.len()) as f64,
                    v[12] / (3 * ts.len()) as f64
                );
            }
            println!("{line}");
        }
    }
    st.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    g.free(ar2.buffer);
    dw.free(&g);
}

#[allow(clippy::too_many_arguments)]
fn mv_one(
    g: &gpu::Gpu,
    mv: &engine::matvec::MatVec,
    ty: gguf::GgmlType,
    w: u64,
    k: u64,
    rows: u32,
    x: u64,
    y: u64,
) {
    let mut rec = g.record(false).unwrap();
    mv.record(&mut rec, ty, w, k, rows, x, y);
    rec.barrier_host();
    g.run(&rec.finish().unwrap()).unwrap();
}

/// The arithmetic of `kernels/mvd_q5_k.comp` (TODO K2) on the CPU, lane by lane in f32 — sub-block decode
/// from the five 16-byte loads, Σ x once per lane, xor-shuffle reduction per wave, join of the two waves —
/// against the f64 reference on rows of a real `attn_qkv_gate`. Checks the decode and the index maps
/// without the GPU; the kernel itself is checked by `matvec_all_types` and `mv_cols`.
#[test]
fn mvd_q5_k_host() {
    if gguf::locate::model().is_none() {
        return eprintln!("model absent, skipped");
    }
    let m = Model::open(gguf::locate::model_path()).unwrap();
    let t = (m.tensors().iter())
        .find(|t| t.name == "blk.0.attn_qkv_gate.weight")
        .unwrap();
    assert_eq!((t.ty, t.dims[0]), (gguf::GgmlType::Q5_K, 2048));
    let x: Vec<f32> = (0..2048u32)
        .map(|i| {
            let h = i.wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
            (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    let byte = |i: u32, sc: &[u32; 3]| (sc[(i >> 2) as usize] >> (8 * (i & 3))) & 0xFF;
    let scale_min = |j: u32, sc: &[u32; 3]| {
        if j < 4 {
            (byte(j, sc) & 63, byte(j + 4, sc) & 63)
        } else {
            (
                (byte(j + 4, sc) & 0xF) | ((byte(j - 4, sc) >> 6) << 4),
                (byte(j + 4, sc) >> 4) | ((byte(j, sc) >> 6) << 4),
            )
        }
    };
    let mut worst = 0f64;
    for r0 in [0u64, 4096, 12288 - 64] {
        let n = 64u64;
        let (want, abs) = reference(&m, t, r0, n, &x);
        for (ri, row) in m.rows(t, r0, n).chunks_exact(1408).enumerate() {
            let mut halves = [0f32; 2];
            for (wave, half) in halves.iter_mut().enumerate() {
                let mut v = [0f32; 32];
                for (lane, v) in v.iter_mut().enumerate() {
                    let sbk = (32 * wave + lane) as u32;
                    let (sb, j) = ((sbk >> 3) as usize, sbk & 7);
                    let (p, sh) = ((j >> 1) as usize, 4 * (j & 1));
                    let xr = &x[32 * sbk as usize..][..32];
                    let mut xs = 0f32;
                    for g in xr.chunks_exact(4) {
                        xs += g[0] + g[1] + g[2] + g[3];
                    }
                    let b = &row[176 * sb..][..176];
                    let w = |i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
                    let (d, dmin) = (
                        quant::f16_to_f32(w(0) as u16),
                        quant::f16_to_f32((w(0) >> 16) as u16),
                    );
                    let (sc, mn) = scale_min(j, &[w(1), w(2), w(3)]);
                    let mut s = 0f32;
                    for g in 0..8 {
                        let (hd, qd) = (w(4 + g), w(4 * (3 + 2 * p) + g));
                        let q = ((qd >> sh) & 0x0F0F_0F0F) | (((hd >> j) & 0x0101_0101) << 4);
                        let wv = [q & 255, (q >> 8) & 255, (q >> 16) & 255, q >> 24];
                        let xg = &xr[4 * g..][..4];
                        s += wv[0] as f32 * xg[0]
                            + wv[1] as f32 * xg[1]
                            + wv[2] as f32 * xg[2]
                            + wv[3] as f32 * xg[3];
                    }
                    *v = d * sc as f32 * s - dmin * mn as f32 * xs;
                }
                for o in [16usize, 8, 4, 2, 1] {
                    let old = v;
                    for l in 0..32 {
                        v[l] = old[l] + old[l ^ o];
                    }
                }
                *half = v[0];
            }
            let y = halves[0] + halves[1];
            let e = (y as f64 - want[ri]).abs() / abs[ri].max(1e-30);
            assert!(
                e <= TOL,
                "row {}: {y} against {}, {e:.2e}",
                r0 + ri as u64,
                want[ri]
            );
            worst = worst.max(e);
        }
    }
    println!("mvd_q5_k on the CPU, 192 rows: worst relative error {worst:.2e}");
}

/// `mvd_q8_0` on every matrix it serves (TODO K2 (b)): all Q8_0 tensors with K 4096 and 2048 rows — the
/// 30 `ssm_out` and the `attn_output` of every attention layer — four columns at once on the device's
/// copy of the weights against the f64 reference, all rows. The columns differ in kind: uniform noise, a
/// few large activations, mostly zeros, small magnitudes.
/// `cargo test -p engine --release --test matvec mvd_q8_0_layers -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn mvd_q8_0_layers() {
    use engine::matvec::{Batch, dense_rows_kernel};
    use gguf::GgmlType;
    let m = Model::open(gguf::locate::model_path()).unwrap();
    let d = dense_rows_kernel(GgmlType::Q8_0, 4096, 2048).expect("MVD turns mvd_q8_0 off");
    let g = Gpu::new().unwrap();
    let (dw, _) = engine::weights::load(&g, &m, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mut ar = g.arena(Heap::Bar, 1 << 20).unwrap();
    let x = ar.alloc(4 * 4096 * 4).unwrap().addr;
    let y = ar.alloc(4 * 2048 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let noise = |i: u32, salt: u32| {
        let h = (i ^ salt.wrapping_mul(0x9e37_79b9)).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
        (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    };
    let xs: Vec<Vec<f32>> = vec![
        (0..4096).map(|i| noise(i, 1)).collect(),
        (0..4096)
            .map(|i| noise(i, 2) * if i % 97 == 0 { 60.0 } else { 1.0 })
            .collect(),
        (0..4096)
            .map(|i| if i % 11 == 0 { noise(i, 3) } else { 0.0 })
            .collect(),
        (0..4096).map(|i| 1e-3 * noise(i, 4)).collect(),
    ];
    for (c, xc) in xs.iter().enumerate() {
        st.upload(
            &g,
            &ar.buffer,
            x - base + (c * 4096 * 4) as u64,
            as_bytes(xc),
        )
        .unwrap();
    }
    st.flush(&g).unwrap();
    let (mut n, mut worst) = ([0usize; 2], [0f64; 2]);
    for t in m.tensors() {
        if t.shard != 0 || t.ty != GgmlType::Q8_0 || t.dims != [4096, 2048] {
            continue;
        }
        let kind = if t.name.ends_with("ssm_out.weight") {
            0
        } else {
            assert!(t.name.ends_with("attn_output.weight"), "{}", t.name);
            1
        };
        let dt = dw.get(&t.name).unwrap();
        let mut rec = g.record(false).unwrap();
        rec.fill(&ar.buffer, y - base, 4 * 2048 * 4, 0x7fc0_0000);
        rec.barrier();
        let bt = Batch::cols(4, 4096, 2048);
        mv.record_batch(&mut rec, dt.ty, dt.addr, 4096, 2048, x, y, &bt);
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
        let mut got = vec![0f32; 4 * 2048];
        g.download(&ar.buffer, y - base, unsafe {
            std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4)
        })
        .unwrap();
        for (c, xc) in xs.iter().enumerate() {
            let (want, abs) = reference(&m, t, 0, 2048, xc);
            for r in 0..2048 {
                let v = got[2048 * c + r];
                let e = (v as f64 - want[r]).abs() / abs[r].max(1e-30);
                assert!(
                    e <= TOL,
                    "{} column {c} row {r}: {v} against {}, {e:.2e}",
                    t.name,
                    want[r]
                );
                worst[kind] = worst[kind].max(e);
            }
        }
        n[kind] += 1;
    }
    assert!(n[0] == 30 && n[1] >= 10, "tensors found: {n:?}");
    println!(
        "mvd_q8_0 ({} rows per workgroup, {} threads), 4 columns × 2048 rows against f64: {} ssm_out worst \
         {:.2e}, {} attn_output worst {:.2e} (tolerance {TOL:e})",
        d.rpg, d.wg, n[0], worst[0], n[1], worst[1]
    );
    st.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// The arithmetic of `kernels/mvd_q8_0.comp` (TODO K2 (b), `inc/rows_q8_0.glsl`) on the CPU, lane by lane
/// in f32 — the nine aligned words over every lane's 34-byte block, the 16-bit shift of even blocks,
/// xor-shuffle reduction per wave, join of the four waves — against the f64 reference on rows of a real
/// `ssm_out`; and the slot of wave sums every row of a workgroup gets, for every shape the kernel takes.
/// Checks the decode and the index maps without the GPU; the kernel itself is checked by
/// `matvec_all_types`, `mv_cols` and `mvd_q8_0_layers`.
#[test]
fn mvd_q8_0_host() {
    if gguf::locate::model().is_none() {
        return eprintln!("model absent, skipped");
    }
    let m = Model::open(gguf::locate::model_path()).unwrap();
    let t = m.tensor("blk.0.ssm_out.weight").unwrap();
    assert_eq!(
        (t.ty, t.dims[0], t.ty.row_bytes(4096)),
        (gguf::GgmlType::Q8_0, 4096, 4352)
    );
    let x: Vec<f32> = (0..4096u32)
        .map(|i| {
            let h = i.wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
            (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    let mut worst = 0f64;
    for r0 in [0u64, 1024, 2048 - 64] {
        let n = 64u64;
        let (want, abs) = reference(&m, t, r0, n, &x);
        for (ri, row) in m.rows(t, r0, n).chunks_exact(4352).enumerate() {
            let mut waves = [0f32; 4];
            for (wave, sum) in waves.iter_mut().enumerate() {
                let mut v = [0f32; 32];
                for (lane, v) in v.iter_mut().enumerate() {
                    let bk = 32 * wave + lane;
                    let base = (34 * bk) & !3;
                    let u: [u32; 9] = std::array::from_fn(|i| {
                        u32::from_le_bytes(row[base + 4 * i..base + 4 * i + 4].try_into().unwrap())
                    });
                    let odd = bk & 1 == 1;
                    let d = quant::f16_to_f32(if odd {
                        (u[0] >> 16) as u16
                    } else {
                        u[0] as u16
                    });
                    let xr = &x[32 * bk..][..32];
                    let mut s = 0f32;
                    for g in 0..8 {
                        let q = if odd {
                            u[g + 1]
                        } else {
                            (u[g] >> 16) | (u[g + 1] << 16)
                        };
                        let wv: [f32; 4] =
                            std::array::from_fn(|e| ((q >> (8 * e)) as u8 as i8) as f32);
                        let xg = &xr[4 * g..][..4];
                        s += wv[0] * xg[0] + wv[1] * xg[1] + wv[2] * xg[2] + wv[3] * xg[3];
                    }
                    *v = d * s;
                }
                for o in [16usize, 8, 4, 2, 1] {
                    let old = v;
                    for l in 0..32 {
                        v[l] = old[l] + old[l ^ o];
                    }
                }
                *sum = v[0];
            }
            let y = (waves[0] + waves[1]) + (waves[2] + waves[3]);
            let e = (y as f64 - want[ri]).abs() / abs[ri].max(1e-30);
            assert!(
                e <= TOL,
                "row {}: {y} against {}, {e:.2e}",
                r0 + ri as u64,
                want[ri]
            );
            worst = worst.max(e);
        }
    }
    for rpg in [8u32, 16, 32, 64] {
        for wg in [128u32, 256] {
            let streams = wg / 128;
            let mut slots = vec![0u32; rpg as usize];
            for stream in 0..streams {
                for i in 0..rpg.div_ceil(streams) {
                    if let Some(s) = slots.get_mut((stream + streams * i) as usize) {
                        *s += 1;
                    }
                }
            }
            assert!(slots.iter().all(|&n| n == 1), "rpg {rpg}, wg {wg}: slots");
        }
    }
    println!("mvd_q8_0 on the CPU, 192 rows: worst relative error {worst:.2e}");
}

/// TODO K5: the skeleton's virtual lanes (`VLPR` in `kernels/inc/matvec.glsl`) on the CPU in f32 — VL lanes
/// each summing their units in order, then the xor shuffles VL / 2 … 1, against L lanes standing in for
/// VL / L of them, joining their partial sums in the tree's order, then shuffling over L lanes. Every
/// (units, VL, L) of the Q8_0 shapes `MV_NARROW` is meant for, on random dots of mixed magnitudes.
#[test]
fn virtual_lanes_host() {
    let mut seed = 5u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let m = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0;
        m * [1e-3f32, 1.0, 37.0, 1e4][(seed & 3) as usize]
    };
    // the lanes' sums after their unit loops (lane v: units v, v + lanes, …), then the xor tree
    let wide = |a: &[f32], vl: usize| -> f32 {
        let mut v: Vec<f32> = (0..vl)
            .map(|l| {
                let mut s = 0f32;
                let mut u = l;
                while u < a.len() {
                    s += a[u];
                    u += vl;
                }
                s
            })
            .collect();
        let mut o = vl / 2;
        while o > 0 {
            v = (0..vl).map(|l| v[l] + v[l ^ o]).collect();
            o /= 2;
        }
        v[0]
    };
    let narrow = |a: &[f32], vl: usize, l: usize| -> f32 {
        let nv = vl / l;
        let mut lanes: Vec<f32> = (0..l)
            .map(|lane| {
                let mut av: Vec<f32> = (0..nv)
                    .map(|j| {
                        let mut s = 0f32;
                        let mut u = lane + l * j;
                        while u < a.len() {
                            s += a[u];
                            u += vl;
                        }
                        s
                    })
                    .collect();
                let mut h = nv / 2;
                while h > 0 {
                    for j in 0..h {
                        av[j] += av[j + h];
                    }
                    h /= 2;
                }
                av[0]
            })
            .collect();
        let mut o = l / 2;
        while o > 0 {
            lanes = (0..l).map(|x| lanes[x] + lanes[x ^ o]).collect();
            o /= 2;
        }
        lanes[0]
    };
    let mut n = 0;
    for (units, vl, ls) in [
        (32usize, 16usize, &[8usize, 4, 2][..]),
        (32, 32, &[16, 8, 4]),
        (8, 8, &[4, 2]),
        (64, 16, &[8, 4]),
    ] {
        for _ in 0..2000 {
            let a: Vec<f32> = (0..units).map(|_| rnd()).collect();
            let want = wide(&a, vl);
            for &l in ls {
                assert_eq!(
                    narrow(&a, vl, l).to_bits(),
                    want.to_bits(),
                    "{units} {vl} {l}"
                );
                n += 1;
            }
        }
    }
    // the plain 16-lane loop over 32 units (a_l + a_l+16, then shuffles) is already the 32-lane form's
    for _ in 0..2000 {
        let a: Vec<f32> = (0..32).map(|_| rnd()).collect();
        assert_eq!(wide(&a, 16).to_bits(), wide(&a, 32).to_bits());
    }
    println!("{n} rows: virtual lanes bit-identical to the wide form");
}

/// TODO K5: `MV_NARROW` on the card. Each Q8_0 skeleton shape of the window with fewer lanes standing in
/// for its own (virtual lanes) must give, at 1–4 columns, the bits of its own form's 1-column calls. Then
/// cold chains over every layer's matrix (µs per matrix, minimum of 25, own form and each narrow shape
/// in turn, 3 passes) to pick the shapes and the column count they start at.
/// `cargo test -p engine --release --test matvec mv_virtual_lanes -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn mv_virtual_lanes() {
    use engine::matvec::{Batch, Rule, Shapes};
    use engine::weights::load;
    use gguf::GgmlType;
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = gpu::Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let mut mv = engine::matvec::MatVec::new(&g).unwrap();
    // the own forms: no narrow shapes at any column count (the default has some from 4 columns on)
    let own = Shapes {
        narrow: [None; 4],
        ..mv.shapes
    };
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let x = ar.alloc(4 * 8192 * 4).unwrap().addr;
    let y1 = ar.alloc(4 * 8192 * 4).unwrap().addr;
    let y4 = ar.alloc(4 * 8192 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let mut st = gpu::Staging::new(&g, 1 << 20).unwrap();
    let mut seed = 3u32;
    let xs: Vec<u8> = (0..4 * 8192)
        .flat_map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5).to_le_bytes()
        })
        .collect();
    st.upload(&g, &ar.buffer, x - base, &xs).unwrap();
    st.flush(&g).unwrap();
    let read = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, a - base, &mut b).unwrap();
        b
    };
    let rule = |k: u64, rows: u32, lpr: u32, wg: u32| Rule {
        ty: GgmlType::Q8_0,
        k,
        rows,
        lpr,
        wg,
    };
    // (tensor of one layer, layers for the chains, narrow shapes)
    let attn: Vec<usize> = (0..10).map(|i| 3 + 4 * i).collect();
    let all: Vec<usize> = (0..40).collect();
    let cases: [(&str, &[usize], Vec<Rule>); 4] = [
        (
            "attn_q",
            &attn,
            vec![
                rule(2048, 8192, 8, 256),
                rule(2048, 8192, 4, 256),
                rule(2048, 8192, 8, 128),
            ],
        ),
        (
            "ffn_gate_shexp",
            &all,
            vec![
                rule(2048, 512, 16, 64),
                rule(2048, 512, 8, 64),
                rule(2048, 512, 16, 128),
            ],
        ),
        (
            "attn_k",
            &attn,
            vec![rule(2048, 512, 16, 64), rule(2048, 512, 8, 64)],
        ),
        (
            "ffn_down_shexp",
            &all,
            vec![
                rule(512, 2048, 4, 256),
                rule(512, 2048, 4, 128),
                rule(512, 2048, 2, 256),
            ],
        ),
    ];
    for (name, layers, narrows) in &cases {
        let t = dw.get(&format!("blk.{}.{name}.weight", layers[0])).unwrap();
        assert_eq!(t.ty, GgmlType::Q8_0);
        let (k, rows) = (t.dims[0], t.dims[1] as u32);
        let (k32, n) = (k as u32, rows as usize * 4);
        mv.shapes = own;
        for c in 0..4u32 {
            let (xc, yc) = (x + 4 * (c * k32) as u64, y1 + 4 * (c * 8192) as u64);
            mv_one(&g, &mv, t.ty, t.addr, k, rows, xc, yc);
        }
        let want = read(y1, 4 * 8192);
        for nr in narrows {
            let mut narrow = [None; 4];
            narrow[0] = Some(*nr);
            mv.shapes = Shapes {
                narrow,
                narrow_cols: 1,
                ..own
            };
            for cols in 1..=4u32 {
                let mut rec = g.record(false).unwrap();
                rec.fill(&ar.buffer, y4 - base, 4 * 8192 * 4, 0);
                rec.barrier();
                mv.record_batch(
                    &mut rec,
                    t.ty,
                    t.addr,
                    k,
                    rows,
                    x,
                    y4,
                    &Batch::cols(cols, k32, 8192),
                );
                rec.barrier_host();
                g.run(&rec.finish().unwrap()).unwrap();
                let got = read(y4, 4 * 8192);
                let same = (0..cols as usize).all(|c| {
                    let o = c * 8192 * 4;
                    got[o..o + n] == want[o..o + n]
                });
                assert!(same, "{name} {}x{} at {cols} columns", nr.lpr, nr.wg);
            }
            println!(
                "{name:<15} K {k} rows {rows}: {} lanes / {} threads, 1–4 columns bit-identical to the own form's 1-column calls",
                nr.lpr, nr.wg
            );
        }
    }
    // cold chains: every layer's matrix once per chain
    for pass in 0..3 {
        for (name, layers, narrows) in &cases {
            let ts: Vec<_> = layers
                .iter()
                .map(|il| dw.get(&format!("blk.{il}.{name}.weight")).unwrap())
                .collect();
            let (k, rows) = (ts[0].dims[0], ts[0].dims[1] as u32);
            let forms: Vec<(String, Shapes)> = std::iter::once(("own".to_string(), own))
                .chain(narrows.iter().map(|nr| {
                    let mut narrow = [None; 4];
                    narrow[0] = Some(*nr);
                    (
                        format!("{}x{}", nr.lpr, nr.wg),
                        Shapes {
                            narrow,
                            narrow_cols: 1,
                            ..own
                        },
                    )
                }))
                .collect();
            for (label, sh) in &forms {
                mv.shapes = *sh;
                let mut line = format!("pass {pass} {name:<15} {label:<7}");
                for cols in 1..=4u32 {
                    let mut rec = g.record_span().unwrap();
                    for t in &ts {
                        mv.record_batch(
                            &mut rec,
                            t.ty,
                            t.addr,
                            k,
                            rows,
                            x,
                            y4,
                            &Batch::cols(cols, k as u32, 8192),
                        );
                        rec.barrier();
                    }
                    let c = rec.finish().unwrap();
                    let mut v: Vec<f64> = (0..25)
                        .map(|_| g.run(&c).unwrap().unwrap().total_us)
                        .collect();
                    v.sort_by(f64::total_cmp);
                    line += &format!("  {cols}: {:6.2}", v[0] / ts.len() as f64);
                }
                println!("{line}");
            }
        }
    }
    mv.shapes = own;
    st.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// TODO K10: the decoder forms of the routed-expert kernels give the same bits. `mvr_iq4_xs` with its
/// codebook in workgroup-shared memory (`MVR_LUT` 1) and as a shared table of byte pairs (2) against the
/// constant array (0); `mvr_q4_k` converting masked bytes (`MVR_Q4B`) against nibble by nibble. Every
/// layer's gate / up / down experts, 8 and 32 slots of the 1-column kernel (window columns without the
/// shared read) and the shared read at 2–4 columns, shared and unique experts mixed. Then cold chains
/// per form: every layer's matrix once per chain, µs per layer (minimum of 25) at 8 / 16 / 24 / 32 slots,
/// 3 passes, forms interleaved.
/// `cargo test -p engine --release --test matvec mvr_forms_same_bits -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn mvr_forms_same_bits() {
    use engine::matvec::{Batch, Shapes};
    use engine::weights::load;
    use gguf::GgmlType;
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = gpu::Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let mut mv = engine::matvec::MatVec::new(&g).unwrap();
    mv.rows_kernels = true;
    let def = Shapes::from_env();
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let x = ar.alloc(32 * 2048 * 4).unwrap().addr;
    let yb = ar.alloc(32 * 2048 * 4).unwrap().addr;
    let ids = ar.alloc(32 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let mut st = gpu::Staging::new(&g, 1 << 20).unwrap();
    let mut seed = 7u32;
    let xs: Vec<u8> = (0..32 * 2048)
        .flat_map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5).to_le_bytes()
        })
        .collect();
    st.upload(&g, &ar.buffer, x - base, &xs).unwrap();
    // as `mv_cols`: four experts every column shares, at changing ranks, four unique per column
    let hits: Vec<u8> = (0..32u32)
        .flat_map(|slot| {
            let rank = (slot % 8 + slot / 8) % 8;
            (if rank < 4 {
                3 * rank + 1
            } else {
                8 * (1 + slot / 8) + rank + 100
            })
            .to_le_bytes()
        })
        .collect();
    st.upload(&g, &ar.buffer, ids - base, &hits).unwrap();
    st.flush(&g).unwrap();
    let read = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, a - base, &mut b).unwrap();
        b
    };
    // (tensor, slots per input) and the forms of its kernel: reference first
    let iq4 = |lut| Shapes {
        mvr_lut: lut,
        dedup: false,
        ..def
    };
    let q4 = |b| Shapes {
        mvr_q4b: b,
        dedup: false,
        ..def
    };
    // (tensor, slots per input, type, forms)
    type Case = (&'static str, u32, GgmlType, Vec<(&'static str, Shapes)>);
    let tensors: [Case; 3] = [
        (
            "ffn_gate_exps",
            8,
            GgmlType::IQ4_XS,
            vec![("lut0", iq4(0)), ("lut1", iq4(1)), ("lut2", iq4(2))],
        ),
        (
            "ffn_up_exps",
            8,
            GgmlType::IQ4_XS,
            vec![("lut0", iq4(0)), ("lut1", iq4(1)), ("lut2", iq4(2))],
        ),
        (
            "ffn_down_exps",
            1,
            GgmlType::Q4_K,
            vec![("nibble", q4(false)), ("bytes", q4(true))],
        ),
    ];
    let bt = |t: &engine::weights::DeviceTensor, slots: u32, cols: u32, x_div: u32| Batch {
        slots,
        expert_cols: cols,
        ids,
        w_stride: t.bytes / t.dims[2],
        x_stride: t.dims[0] as u32,
        x_div,
        y_stride: t.dims[1] as u32,
        ..Batch::ONE
    };
    let mut checked = 0;
    let mut other = Vec::new();
    for (name, x_div, ty, forms) in &tensors {
        for il in 0..40 {
            let t = dw.get(&format!("blk.{il}.{name}.weight")).unwrap();
            if t.ty != *ty {
                other.push(format!("blk.{il}.{name} {}", t.ty));
                continue;
            }
            let (k, rows) = (t.dims[0], t.dims[1] as u32);
            // (slots, expert columns, shared read)
            for (slots, cols, dedup) in [
                (8, 1, false),
                (32, 1, false),
                (16, 2, true),
                (24, 3, true),
                (32, 4, true),
            ] {
                let n = (slots * rows) as usize;
                let mut want: Option<Vec<u8>> = None;
                for (label, sh) in forms {
                    mv.shapes = Shapes { dedup, ..*sh };
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, yb - base, 32 * 2048 * 4, 0x7fc0_0000);
                    rec.barrier();
                    mv.record_batch(
                        &mut rec,
                        t.ty,
                        t.addr,
                        k,
                        rows,
                        x,
                        yb,
                        &bt(t, slots, cols, *x_div),
                    );
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    let got = read(yb, n);
                    match &want {
                        None => want = Some(got),
                        Some(w) => {
                            let bad = (w.chunks(4).zip(got.chunks(4)))
                                .filter(|(p, q)| p != q)
                                .count();
                            assert_eq!(
                                bad, 0,
                                "blk.{il}.{name} {label}: {slots} slots, {cols} columns, dedup {dedup}: {bad} rows differ"
                            );
                        }
                    }
                }
                checked += 1;
            }
        }
        let labels: Vec<&str> = forms.iter().map(|f| f.0).collect();
        println!(
            "{name}: forms {labels:?} bit-identical on every layer of type {ty}, 8 / 32 slots and the shared read at 2–4 columns"
        );
    }
    println!("{checked} cases bit-identical; not on these kernels (other types): {other:?}");
    // cold chains
    for pass in 0..3 {
        for (name, x_div, ty, forms) in &tensors {
            let ts: Vec<_> = (0..40)
                .map(|il| dw.get(&format!("blk.{il}.{name}.weight")).unwrap())
                .filter(|t| t.ty == *ty)
                .collect();
            for (label, sh) in forms {
                mv.shapes = *sh;
                let mut line = format!("pass {pass} {name:<14} {label:<7}");
                for slots in [8u32, 16, 24, 32] {
                    let mut rec = g.record_span().unwrap();
                    for t in &ts {
                        let (k, rows) = (t.dims[0], t.dims[1] as u32);
                        mv.record_batch(
                            &mut rec,
                            t.ty,
                            t.addr,
                            k,
                            rows,
                            x,
                            yb,
                            &bt(t, slots, 1, *x_div),
                        );
                        rec.barrier();
                    }
                    let c = rec.finish().unwrap();
                    let mut v: Vec<f64> = (0..25)
                        .map(|_| g.run(&c).unwrap().unwrap().total_us)
                        .collect();
                    v.sort_by(f64::total_cmp);
                    line += &format!("  {}: {:6.2}", slots / 8, v[0] / ts.len() as f64);
                }
                println!("{line}");
            }
        }
    }
    mv.shapes = def;
    st.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}
