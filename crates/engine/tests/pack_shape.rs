//! What `pack16.comp` costs by shape (TODO F11): the same bytes as 8,192 pairs × 512 (the routed
//! experts' pack) and as 1,024 tokens × 4,096 (GDN and attention outputs), and three other thread orders
//! (`pack16_order.comp`). Every order must give pack16's tiles bit for bit. Timed twice: on one region
//! again and again, and over 16 regions in turn (more than the card's 96 MB cache), which is what a
//! chunk does to it.
//! `cargo test -p engine --release --test pack_shape -- --ignored --nocapture`

use engine::gemm::{Gemm, pad, x_bytes};
use gpu::{Args, Gpu, Heap, Staging, kernels};

const REGIONS: u64 = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct Pack {
    x: u64,
    dst: u64,
    stride: u32,
    n: u32,
    n_pad: u32,
    kg: u32,
}
unsafe impl Args for Pack {}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

#[test]
#[ignore = "needs the GPU"]
fn pack_shapes() {
    let g = Gpu::new().unwrap();
    let gm = Gemm::new(&g, false).unwrap();
    let orders: Vec<_> = (0..4u32)
        .map(|o| {
            g.kernel("pack16_order", kernels::PACK16_ORDER, 32, &[o])
                .unwrap()
        })
        .collect();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    // (tokens, K): the first two and the last two carry the same bytes
    let shapes = [
        (8192u32, 512u32),
        (1024, 4096),
        (1024, 2048),
        (16384, 512),
        (2048, 4096),
    ];
    let src_max = shapes
        .iter()
        .map(|&(n, k)| n as u64 * k as u64 * 4)
        .max()
        .unwrap();
    let dst_max = shapes.iter().map(|&(n, k)| x_bytes(n, k)).max().unwrap();
    let src = g.buffer(Heap::Device, REGIONS * src_max).unwrap();
    let dst = g.buffer(Heap::Device, REGIONS * dst_max).unwrap();
    let want = g.buffer(Heap::Device, dst_max).unwrap();
    let mut s = 1u64;
    let vals: Vec<f32> = (0..src_max / 4)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
                * if s >> 36 & 15 == 0 { 1e-5 } else { 6.0 }
        })
        .collect();
    for r in 0..REGIONS {
        st.upload(&g, &src, r * src_max, as_bytes(&vals)).unwrap();
    }
    let time = |f: &dyn Fn(&mut gpu::Recorder<'_>, u64), regions: u64| {
        let mut rec = g.record_span().unwrap();
        for r in 0..REGIONS {
            f(&mut rec, r % regions);
            rec.barrier();
        }
        let cmd = rec.finish().unwrap();
        g.run(&cmd).unwrap();
        let mut v: Vec<f64> = (0..7)
            .map(|_| g.run(&cmd).unwrap().unwrap().total_us / REGIONS as f64)
            .collect();
        v.sort_by(f64::total_cmp);
        v[3]
    };
    println!("µs per dispatch, one region / 16 regions in turn");
    println!(
        "{:>7} {:>5} {:>6}  {:>15} {:>15} {:>15} {:>15} {:>15}",
        "tokens", "K", "MB in", "pack16", "order 0", "1 source", "2 lanes", "3 four groups"
    );
    for (n, k) in shapes {
        let (kg, n_pad) = (k / 16, pad(n));
        let bytes = x_bytes(n, k) as usize;
        // one token short of the pad: the zero rows are part of the check
        let nc = n - 1;
        g.once(|r| gm.record_pack(r, src.addr, k, k, nc, want.addr, 0))
            .unwrap();
        let mut a = vec![0u8; bytes];
        g.download(&want, 0, &mut a).unwrap();
        assert!(
            a.iter().filter(|&&b| b != 0).count() > bytes / 2,
            "empty tiles"
        );
        let rec = |kern: &gpu::Kernel, o: usize, r: &mut gpu::Recorder<'_>, reg: u64, n: u32| {
            let args = Pack {
                x: src.addr + reg * src_max,
                dst: dst.addr + reg * dst_max,
                stride: k,
                n,
                n_pad,
                kg,
            };
            let threads = n_pad as u64 * kg as u64 / if o == 3 { 4 } else { 1 };
            r.dispatch(kern, [threads.div_ceil(256) as u32, 1, 1], &args);
        };
        let mut line = format!(
            "{n:>7} {k:>5} {:>6.1} ",
            (n as u64 * k as u64 * 4) as f64 / 1e6
        );
        let t = |f: &dyn Fn(&mut gpu::Recorder<'_>, u64)| {
            format!(" {:>6.1} / {:>6.1}", time(f, 1), time(f, REGIONS))
        };
        line += &t(&|r, reg| {
            gm.record_pack(
                r,
                src.addr + reg * src_max,
                k,
                k,
                n,
                dst.addr + reg * dst_max,
                0,
            )
        });
        for (o, kern) in orders.iter().enumerate() {
            g.once(|r| {
                r.fill(&dst, 0, bytes as u64, 0x3333_3333);
                r.barrier();
                rec(kern, o, r, 0, nc);
            })
            .unwrap();
            let mut b = vec![0u8; bytes];
            g.download(&dst, 0, &mut b).unwrap();
            let differ = a.chunks(2).zip(b.chunks(2)).filter(|(x, y)| x != y).count();
            assert_eq!(differ, 0, "{n} × {k}, order {o}: tiles differ from pack16");
            line += &t(&|r, reg| rec(kern, o, r, reg, n));
        }
        println!("{line}");
    }
    println!("all orders: the same tiles as pack16");
    for k in orders {
        g.destroy_kernel(k);
    }
    gm.destroy(&g);
    for b in [src, dst, want] {
        g.free(b);
    }
}
