//! Compiles one kernel to gfx1100 code on RADV's null winsys — no hardware is opened, so this runs while
//! the card is busy — and lets the driver print what the compiler made of it (TODO K6):
//! `RADV_FORCE_FAMILY=navi31 RADV_DEBUG=shaderstats cargo run --release -p gpu --example shaderstats --
//! <file.spv> <wave size> [specialization constant 0, 1, …]`
//! (`RADV_DEBUG=shaders,shaderstats` adds the assembly). `tools/shaderstats.sh` wraps it per kernel.
//! Waves per SIMD follow from the VGPR count: 1,536 wave32 VGPRs per SIMD in granules of 24, at most 16
//! waves (Mesa `aco_ir.cpp`, `init_program` for Navi31).

fn main() {
    assert!(
        std::env::var("RADV_FORCE_FAMILY").is_ok(),
        "set RADV_FORCE_FAMILY=navi31: this tool must not open the card"
    );
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        a.len() >= 2,
        "usage: <file.spv> <wave size> [spec constants]"
    );
    let spv = std::fs::read(&a[0]).expect("spv file");
    let wave: u32 = a[1].parse().expect("wave size");
    let spec: Vec<u32> = a[2..]
        .iter()
        .map(|v| v.parse().expect("spec constant"))
        .collect();
    let g = gpu::Gpu::new().expect("null device");
    let k = g
        .kernel("shaderstats", &spv, wave, &spec)
        .expect("pipeline");
    g.destroy_kernel(k);
}
