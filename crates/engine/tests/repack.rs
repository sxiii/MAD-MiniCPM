//! TODO K7: what the native block layout costs — the micro-benchmark that has to come before any repack.
//!
//! Q8_0 is the layout the compiled code pays for (K10: 17 of ≈ 126 loop instructions of `mvd_q8_0`
//! realign 34-byte blocks). `mvd_q8_0_repack` copies every matrix that kernel serves (the 30 `ssm_out`
//! and the `attn_output` of each attention layer, K 4096 × 2048 rows) into a repacked form — quants as
//! an aligned plane, block scales apart — and runs `kernels/xp_mvd_q8_0_rp.comp`, the same kernel on
//! that form, against the shipped one: bits first, then cold chains at 1–4 columns.
//! `cargo test -p engine --release --test repack -- --ignored --nocapture`

use engine::matvec::{Batch, MatVec, MvArgs, dense_rows_kernel};
use gguf::{GgmlType, Model};
use gpu::{Gpu, Heap, Staging, kernels};

const K: usize = 4096;
const ROWS: usize = 2048;
/// Native row: 128 blocks of {f16 d; i8 q[32]}.
const ROW_NATIVE: usize = 128 * 34;

/// (quants `i8[rows][4096]`, scales `f16[rows][128]`) of a native Q8_0 matrix.
fn repack(native: &[u8]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(native.len(), ROWS * ROW_NATIVE);
    let (mut q, mut s) = (Vec::with_capacity(ROWS * K), Vec::with_capacity(ROWS * 256));
    for b in native.chunks_exact(34) {
        s.extend_from_slice(&b[..2]);
        q.extend_from_slice(&b[2..]);
    }
    (q, s)
}

/// The native bytes back from the repacked planes.
fn unpack(q: &[u8], s: &[u8]) -> Vec<u8> {
    let mut n = Vec::with_capacity(ROWS * ROW_NATIVE);
    for (qb, sb) in q.chunks_exact(32).zip(s.chunks_exact(2)) {
        n.extend_from_slice(sb);
        n.extend_from_slice(qb);
    }
    n
}

#[test]
fn repack_round_trip() {
    let native: Vec<u8> = (0..ROWS * ROW_NATIVE)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[3])
        .collect();
    let (q, s) = repack(&native);
    assert_eq!((q.len(), s.len()), (ROWS * K, ROWS * 256));
    assert_eq!(unpack(&q, &s), native);
}

#[test]
#[ignore = "needs the GPU"]
fn mvd_q8_0_repack() {
    let m = Model::open(gguf::locate::model_path()).unwrap();
    let d =
        dense_rows_kernel(GgmlType::Q8_0, K as u64, ROWS as u32).expect("MVD turns mvd_q8_0 off");
    let g = Gpu::new().unwrap();
    let (dw, _) = engine::weights::load(&g, &m, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mut ar = g.arena(Heap::Bar, 1 << 20).unwrap();
    let x = ar.alloc(4 * K as u64 * 4).unwrap().addr;
    let y = ar.alloc(4 * ROWS as u64 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let noise = |i: u32, salt: u32| {
        let h = (i ^ salt.wrapping_mul(0x9e37_79b9)).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
        (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    };
    let xs: Vec<f32> = (0..4 * K as u32)
        .map(|i| noise(i, 7) * if i % 97 == 0 { 60.0 } else { 1.0 })
        .collect();
    st.upload(&g, &ar.buffer, x - base, unsafe {
        std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4)
    })
    .unwrap();

    // the matrices and their repacked copies (356 MB native, the same again repacked)
    let ts: Vec<_> = (m.tensors().iter())
        .filter(|t| t.shard == 0 && t.ty == GgmlType::Q8_0 && t.dims == [K as u64, ROWS as u64])
        .collect();
    assert_eq!(ts.len(), 40, "30 ssm_out + 10 attn_output");
    let per =
        ((ROWS * K) as u64).next_multiple_of(256) + ((ROWS * 256) as u64).next_multiple_of(256);
    let mut rp = g.arena(Heap::Device, ts.len() as u64 * per).unwrap();
    // (native address, quants address, scales address)
    let mut mats: Vec<(u64, u64, u64)> = Vec::new();
    for t in &ts {
        let native = m.data(t);
        let (q, s) = repack(native);
        assert_eq!(unpack(&q, &s), native, "{}: round trip", t.name);
        let (qa, sa) = (
            rp.alloc(q.len() as u64).unwrap(),
            rp.alloc(s.len() as u64).unwrap(),
        );
        st.upload(&g, &rp.buffer, qa.addr - rp.buffer.addr, &q)
            .unwrap();
        st.upload(&g, &rp.buffer, sa.addr - rp.buffer.addr, &s)
            .unwrap();
        mats.push((dw.get(&t.name).unwrap().addr, qa.addr, sa.addr));
    }
    st.flush(&g).unwrap();

    let xp: Vec<_> = (1..=4u32)
        .map(|c| {
            g.kernel(
                "xp_mvd_q8_0_rp",
                kernels::XP_MVD_Q8_0_RP,
                d.wave,
                &[c, d.wg],
            )
            .unwrap()
        })
        .collect();
    let groups = (ROWS as u32).div_ceil(d.rpg);
    let record = |rec: &mut gpu::Recorder<'_>, mat: &(u64, u64, u64), cols: u32, repacked: bool| {
        if !repacked {
            let bt = Batch::cols(cols, K as u32, ROWS as u32);
            mv.record_batch(rec, GgmlType::Q8_0, mat.0, K as u64, ROWS as u32, x, y, &bt);
            return;
        }
        let args = MvArgs {
            w: mat.1,
            x,
            y,
            row_bytes: K as u32,
            units: (K / 64) as u32,
            rows: ROWS as u32,
            x_div: 1,
            ids: mat.2,
            w_stride: 0,
            x_stride: 0,
            y_stride: 0,
            x_col: K as u32,
            y_col: ROWS as u32,
        };
        rec.dispatch(&xp[cols as usize - 1], [groups, 1, 1], &args);
    };

    // bits: every matrix, 1..4 columns
    let mut cases = 0usize;
    for (i, mat) in mats.iter().enumerate() {
        for cols in 1..=4u32 {
            let mut out = [Vec::new(), Vec::new()];
            for (o, repacked) in out.iter_mut().zip([false, true]) {
                let mut rec = g.record(false).unwrap();
                rec.fill(&ar.buffer, y - base, 4 * ROWS as u64 * 4, 0x7fc0_0000);
                rec.barrier();
                record(&mut rec, mat, cols, repacked);
                rec.barrier_host();
                g.run(&rec.finish().unwrap()).unwrap();
                *o = vec![0u8; cols as usize * ROWS * 4];
                g.download(&ar.buffer, y - base, o).unwrap();
            }
            assert!(out[0] == out[1], "{} at {cols} columns", ts[i].name);
            assert!(
                out[0]
                    .chunks_exact(4)
                    .all(|b| b != 0x7fc0_0000u32.to_le_bytes()),
                "{}: rows not written",
                ts[i].name
            );
            cases += 1;
        }
    }
    println!(
        "mvd_q8_0 ({} rows per workgroup, {} threads, wave{}): repacked form bit-identical on {cases} cases \
         ({} matrices × 1–4 columns)",
        d.rpg,
        d.wg,
        d.wave,
        mats.len()
    );

    // cold chains: every matrix once per chain (356 MB, the Infinity Cache holds 96), µs per matrix
    for pass in 0..3 {
        for repacked in [false, true] {
            let mut line = format!(
                "pass {pass} {:<9}",
                if repacked { "repacked" } else { "native" }
            );
            for cols in 1..=4u32 {
                let mut rec = g.record_span().unwrap();
                for mat in &mats {
                    record(&mut rec, mat, cols, repacked);
                    rec.barrier();
                }
                let c = rec.finish().unwrap();
                let mut v: Vec<f64> = (0..25)
                    .map(|_| g.run(&c).unwrap().unwrap().total_us)
                    .collect();
                v.sort_by(f64::total_cmp);
                line += &format!(
                    "  {cols} col: {:6.2} (median {:6.2})",
                    v[0] / mats.len() as f64,
                    v[12] / mats.len() as f64
                );
            }
            println!("{line}");
        }
    }
    for k in xp {
        g.destroy_kernel(k);
    }
    st.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    g.free(rp.buffer);
    dw.free(&g);
}
