//! Allocates device memory in 1 GiB steps and prints the Vulkan budget next to the kernel's own
//! counters, to see where RADV's budget comes from and when buffers start to land in GTT.
//! `cargo run -p gpu --release --example vram_probe -- <max steps> [hold seconds] [step MiB = 1024]`
//! With `hold seconds` the memory stays allocated that long: a stand-in for a desktop that grows next
//! to a loaded engine (TODO L6). Since L12 `vk budget` is capped by the kernel's invisible free VRAM,
//! so the probe stops with "allocation failed" instead of spilling into GTT.
use gpu::{Gpu, Heap, gib};

fn sysfs(f: &str) -> u64 {
    std::fs::read_to_string(format!("/sys/class/drm/card1/device/{f}"))
        .map_or(0, |s| s.trim().parse().unwrap_or(0))
}

fn main() {
    let max: u32 = std::env::args().nth(1).map_or(20, |s| s.parse().unwrap());
    let step: u64 = std::env::args().nth(3).map_or(1024, |s| s.parse().unwrap()) << 20;
    let g = Gpu::new().unwrap();
    let mut bufs = Vec::new();
    let show = |n: u32, g: &Gpu| {
        let b = g.budget(Heap::Device).unwrap();
        println!(
            "{n:3} steps  vk budget {:7.3}  vk usage {:7.3}  vk free {:7.3}   sysfs vram {:7.3}  invisible free {:6.3}  gtt {:6.3}",
            gib(b.budget),
            gib(b.usage),
            gib(b.free()),
            gib(sysfs("mem_info_vram_used")),
            gib(g.vram_invisible_free().unwrap_or(0)),
            gib(sysfs("mem_info_gtt_used"))
        );
    };
    show(0, &g);
    for n in 1..=max {
        let b = match g.buffer(Heap::Device, step) {
            Ok(b) => b,
            Err(e) => {
                println!("{n:3} steps  allocation failed: {e}");
                break;
            }
        };
        // touch it so the kernel really places it
        g.once(|r| r.fill(&b, 0, step, n)).unwrap();
        bufs.push(b);
        show(n, &g);
    }
    if let Some(s) = std::env::args().nth(2) {
        let s: u64 = s.parse().unwrap();
        println!("holding for {s} s");
        for _ in 0..s {
            std::thread::sleep(std::time::Duration::from_secs(1));
            // keep the pages in use so the kernel has no reason to prefer evicting them
            g.once(|r| {
                for b in &bufs {
                    r.fill(b, 0, 1 << 20, 1);
                }
            })
            .unwrap();
        }
        show(max, &g);
    }
    for b in bufs {
        g.free(b);
    }
}
