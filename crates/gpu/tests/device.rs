//! GPU self-tests. They need the card free (no model loaded), so they are ignored by default:
//! `cargo test -p gpu --release -- --ignored --test-threads=1 --nocapture`

use gpu::{Args, Error, Gpu, Heap, Staging, gib, kernels};

#[repr(C)]
#[derive(Clone, Copy)]
struct Axpy {
    x: u64,
    y: u64,
    a: f32,
    n: u32,
}
unsafe impl Args for Axpy {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Three {
    a: u64,
    b: u64,
    c: u64,
}
unsafe impl Args for Three {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Stream {
    src: u64,
    dst: u64,
    n16: u32,
    pad: u32,
}
unsafe impl Args for Stream {}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}
fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, size_of_val(v)) }
}

#[test]
#[ignore = "needs the GPU"]
fn device_and_budgets() {
    let g = Gpu::new().unwrap();
    println!(
        "device {}  compute queue family {}  ts {:.2} ns/tick",
        g.name, g.queue_family, g.ts_period_ns
    );
    for h in [Heap::Device, Heap::Bar, Heap::Host] {
        let b = g.budget(h).unwrap();
        println!(
            "{h:?}: vk heap {}  size {:.3} GiB  budget {:.3}  usage {:.3}  free {:.3}",
            g.heap_index(h).unwrap(),
            gib(b.size),
            gib(b.budget),
            gib(b.usage),
            gib(b.free())
        );
        assert!(b.size > 0);
    }
    assert!(gib(g.budget(Heap::Device).unwrap().size) > 22.0);
    // With resizable BAR the entire VRAM heap can be CPU-visible.
    let too_large = g.budget(Heap::Bar).unwrap().size + 1;
    match g.check_budget(Heap::Bar, too_large, 0) {
        Err(Error::OutOfBudget {
            heap: Heap::Bar, ..
        }) => {}
        r => panic!("expected OutOfBudget, got {r:?}"),
    }
}

#[test]
#[ignore = "needs the GPU"]
fn upload_download_all_heaps() {
    let g = Gpu::new().unwrap();
    let mut st = Staging::new(&g, 16 << 20).unwrap();
    // 100 MiB + odd tail, uploaded at an odd offset, so several double-buffered chunks are used.
    let n = (100 << 20) + 12_345;
    let data: Vec<u8> = (0..n)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761).rotate_right(13) as u8)
        .collect();
    for h in [Heap::Device, Heap::Bar, Heap::Host] {
        let size = if h == Heap::Bar {
            1 << 20
        } else {
            n as u64 + 4096
        };
        let len = (size - 4096) as usize;
        let b = g.buffer(h, size).unwrap();
        let t = std::time::Instant::now();
        st.upload(&g, &b, 1000, &data[..len]).unwrap();
        st.flush(&g).unwrap();
        let up = t.elapsed().as_secs_f64();
        let mut back = vec![0u8; len];
        g.download(&b, 1000, &mut back).unwrap();
        assert!(back == data[..len], "{h:?}: round trip differs");
        println!(
            "{h:?}: {len} B round trip ok, upload {:.2} GB/s",
            len as f64 / up / 1e9
        );
        g.free(b);
    }
    st.destroy(&g);
}

#[test]
#[ignore = "needs the GPU"]
fn arena_alignment() {
    let g = Gpu::new().unwrap();
    let mut a = g.arena(Heap::Device, 1 << 20).unwrap();
    let s1 = a.alloc(3).unwrap();
    let s2 = a.alloc(1000).unwrap();
    assert_eq!(s1.offset, 0);
    assert_eq!(s2.offset, 256);
    assert_eq!(s2.addr, a.buffer.addr + 256);
    assert_eq!(a.buffer.addr % 256, 0);
    assert!(matches!(a.alloc(1 << 20), Err(Error::ArenaFull { .. })));
    let left = a.left();
    a.alloc(left).unwrap();
    g.free(a.buffer);
}

#[test]
#[ignore = "needs the GPU"]
fn axpy_and_subgroups() {
    let g = Gpu::new().unwrap();
    let n = 1_000_003usize;
    let x: Vec<f32> = (0..n).map(|i| (i % 1000) as f32 * 0.5).collect();
    let y: Vec<f32> = (0..n).map(|i| (i % 7) as f32).collect();
    let mut st = Staging::new(&g, 4 << 20).unwrap();
    let bx = g.buffer(Heap::Device, (n * 4) as u64).unwrap();
    let by = g.buffer(Heap::Device, (n * 4) as u64).unwrap();
    st.upload(&g, &bx, 0, as_bytes(&x)).unwrap();
    st.upload(&g, &by, 0, as_bytes(&y)).unwrap();
    st.flush(&g).unwrap();
    let k = g.kernel("axpy", kernels::TEST_AXPY, 32, &[]).unwrap();
    g.once(|r| {
        let args = Axpy {
            x: bx.addr,
            y: by.addr,
            a: 3.0,
            n: n as u32,
        };
        r.dispatch(&k, [(n as u32).div_ceil(256), 1, 1], &args);
        r.barrier();
        r.dispatch(&k, [(n as u32).div_ceil(256), 1, 1], &args);
    })
    .unwrap();
    let mut out = vec![0f32; n];
    g.download(&by, 0, as_bytes_mut(&mut out)).unwrap();
    for i in 0..n {
        assert_eq!(out[i], y[i] + 6.0 * x[i], "axpy at {i}");
    }

    // subgroup reduction with wave32 and wave64; the kernel reports the size it ran with
    let groups = 4096usize;
    let src: Vec<u32> = (0..groups * 256).map(|i| (i as u32) % 977).collect();
    let bs = g.buffer(Heap::Device, (src.len() * 4) as u64).unwrap();
    let bd = g.buffer(Heap::Bar, (groups * 4) as u64).unwrap();
    let bz = g.buffer(Heap::Bar, 256).unwrap();
    st.upload(&g, &bs, 0, as_bytes(&src)).unwrap();
    st.flush(&g).unwrap();
    for wave in [32u32, 64] {
        let k = g
            .kernel("subgroup", kernels::TEST_SUBGROUP, wave, &[])
            .unwrap();
        g.once(|r| {
            r.fill(&bd, 0, (groups * 4) as u64, 0);
            r.barrier();
            r.dispatch(
                &k,
                [groups as u32, 1, 1],
                &Three {
                    a: bs.addr,
                    b: bd.addr,
                    c: bz.addr,
                },
            );
            r.barrier_host();
        })
        .unwrap();
        let mut d = vec![0u32; groups];
        g.download(&bd, 0, as_bytes_mut(&mut d)).unwrap();
        let mut z = [0u32; 1];
        g.download(&bz, 0, as_bytes_mut(&mut z)).unwrap();
        assert_eq!(z[0], wave, "subgroup size");
        for (gi, &v) in d.iter().enumerate() {
            let want: u32 = src[gi * 256..(gi + 1) * 256].iter().sum();
            assert_eq!(v, want, "wave{wave} group {gi}");
        }
        println!("wave{wave}: subgroup reduction ok");
        g.destroy_kernel(k);
    }
    st.destroy(&g);
    for b in [bx, by, bs, bd, bz] {
        g.free(b);
    }
}

#[test]
#[ignore = "needs the GPU"]
fn timers_and_launch_cost() {
    let g = Gpu::new().unwrap();
    let n = 256u32;
    let bx = g.buffer(Heap::Device, 4096).unwrap();
    let by = g.buffer(Heap::Device, 4096).unwrap();
    let k = g.kernel("axpy", kernels::TEST_AXPY, 32, &[]).unwrap();
    let args = Axpy {
        x: bx.addr,
        y: by.addr,
        a: 1.0,
        n,
    };
    // 1,000 tiny dependent dispatches with a barrier between them, replayed, untimed and timed.
    let build = |timed: bool| {
        let mut r = g.record(timed).unwrap();
        r.fill(&bx, 0, 4096, 0);
        r.fill(&by, 0, 4096, 0);
        r.barrier();
        for _ in 0..1000 {
            r.dispatch(&k, [1, 1, 1], &args);
            r.barrier();
        }
        r.finish().unwrap()
    };
    let plain = build(false);
    let timed = build(true);
    for _ in 0..20 {
        g.run(&plain).unwrap();
    }
    let mut wall = Vec::new();
    for _ in 0..7 {
        let t = std::time::Instant::now();
        g.run(&plain).unwrap();
        wall.push(t.elapsed().as_secs_f64() * 1e6 / 1000.0);
    }
    wall.sort_by(f64::total_cmp);
    let tm = g.run(&timed).unwrap().unwrap();
    assert_eq!(tm.each.len(), 1002);
    let by_label = tm.by_label();
    let ax = by_label.iter().find(|e| e.0 == "axpy").unwrap();
    assert_eq!(ax.2, 1000);
    println!(
        "1000 dependent tiny dispatches: wall {:.3} / {:.3} / {:.3} us per dispatch (min/med/max), timed total {:.1} us, axpy mean {:.3} us",
        wall[0],
        wall[3],
        wall[6],
        tm.total_us,
        ax.1 / ax.2 as f64
    );
    let mut ys = [0f32; 256];
    g.download(&by, 0, as_bytes_mut(&mut ys)).unwrap();
    assert!(ys.iter().all(|&v| v == 0.0));
    g.destroy_kernel(k);
    g.free(bx);
    g.free(by);
}

#[test]
#[ignore = "needs the GPU"]
fn bandwidth_roof() {
    let g = Gpu::new().unwrap();
    let size: u64 = 2 << 30;
    g.check_budget(Heap::Device, size, 1 << 30).unwrap();
    let src = g.buffer(Heap::Device, size).unwrap();
    let dst = g.buffer(Heap::Device, 1 << 20).unwrap();
    g.once(|r| r.fill(&src, 0, size, 0x0101_0101)).unwrap();
    let k = g.kernel("stream", kernels::TEST_STREAM, 32, &[]).unwrap();
    let mut best = 0f64;
    for grid in [96u32 * 8, 96 * 16, 96 * 32] {
        let mut r = g.record(true).unwrap();
        r.dispatch(
            &k,
            [grid, 1, 1],
            &Stream {
                src: src.addr,
                dst: dst.addr,
                n16: (size / 16) as u32,
                pad: 0,
            },
        );
        let c = r.finish().unwrap();
        let t = std::time::Instant::now();
        while t.elapsed().as_secs_f64() < 1.0 {
            g.run(&c).unwrap();
        }
        let mut s: Vec<f64> = (0..7)
            .map(|_| size as f64 / (g.run(&c).unwrap().unwrap().total_us * 1e-6) / 1e9)
            .collect();
        s.sort_by(f64::total_cmp);
        println!(
            "stream grid {grid}: {:.0} / {:.0} / {:.0} GB/s",
            s[0], s[3], s[6]
        );
        best = best.max(s[3]);
    }
    // The R9700 measured 636 GB/s on this stream, the XTX 912 GB/s.
    let floor = if g.name.contains("R9700") {
        550.0
    } else {
        700.0
    };
    assert!(best > floor, "bandwidth {best:.0} GB/s, expected > {floor}");
    g.destroy_kernel(k);
    g.free(src);
    g.free(dst);
}
