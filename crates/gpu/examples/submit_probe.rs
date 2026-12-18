//! HS1. Linux, idle GPU, fixed clocks. Run once per AMD_ENGINE_CPU setting.
//! cargo run --release -p gpu --example submit_probe
//! The first two cases use normal submissions. Only the last adds GPU timestamps, to estimate
//! non-GPU time. Timestamp readback is outside the submit + wait clock in all cases.

use gpu::{Args, Commands, Gpu, Heap, kernels};
use std::io;

const SAMPLES: usize = 2000;

#[repr(C)]
#[derive(Clone, Copy)]
struct Stream {
    src: u64,
    dst: u64,
    n16: u32,
    pad: u32,
}
// SAFETY: two 64-bit addresses followed by two words, matching test_stream.comp.
unsafe impl Args for Stream {}

fn counters() -> io::Result<[u64; 3]> {
    let sched = std::fs::read_to_string("/proc/thread-self/sched")?;
    let read = |key| {
        sched
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find_map(|(name, value)| {
                (name.trim() == key)
                    .then(|| value.trim().parse().ok())
                    .flatten()
            })
            .ok_or_else(|| io::Error::other(format!("missing {key} in thread sched")))
    };
    Ok([
        read("se.nr_migrations")?,
        read("nr_voluntary_switches")?,
        read("nr_involuntary_switches")?,
    ])
}

fn quantiles(mut values: Vec<f64>) -> [f64; 3] {
    values.sort_unstable_by(f64::total_cmp);
    [50, 95, 99].map(|p| values[(values.len() * p).div_ceil(100) - 1])
}

fn measure(
    g: &Gpu,
    cmd: &Commands<'_>,
    case: &str,
    cpu: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    for _ in 0..100 {
        g.run(cmd)?;
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    let start = counters()?;
    for _ in 0..SAMPLES {
        let before = g.clock();
        let span = g.run(cmd)?;
        let clock = g.clock() - before;
        let submit = clock.submit_s * 1e6;
        let wall = submit + clock.wait_s * 1e6;
        samples.push((submit, wall, span.map(|t| t.total_us)));
    }
    let end = counters()?;
    let [migrations, voluntary, involuntary] = std::array::from_fn(|i| end[i] - start[i]);
    let cpu = cpu.map_or_else(|| "off".to_string(), |v| v.to_string());
    let report = |key: &str, values| {
        let [p50, p95, p99] = quantiles(values);
        println!(
            "{cpu}\t{case}\t{key}\t{SAMPLES}\t{p50:.3}\t{p95:.3}\t{p99:.3}\t{migrations}\t{voluntary}\t{involuntary}"
        );
    };
    report("submit", samples.iter().map(|s| s.0).collect());
    report("total", samples.iter().map(|s| s.1).collect());
    if samples[0].2.is_some() {
        report("gpu", samples.iter().map(|s| s.2.unwrap()).collect());
        report(
            "residual",
            samples.iter().map(|s| s.1 - s.2.unwrap()).collect(),
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let g = Gpu::new()?;
    let size = 896 << 20;
    g.check_budget(Heap::Device, size + (1 << 20), 1 << 30)?;
    let src = g.buffer(Heap::Device, size)?;
    let dst = g.buffer(Heap::Device, 1 << 20)?;
    g.once(|r| r.fill(&src, 0, size, 0x0101_0101))?;
    let k = g.kernel("stream", kernels::TEST_STREAM, 32, &[])?;
    let cpu = benchrun::affinity::pin_from_env()?;
    println!("cpu\tcase\tmetric\tn\tp50_us\tp95_us\tp99_us\tmigrations\tvoluntary\tinvoluntary");
    measure(&g, &g.record(false)?.finish()?, "empty", cpu)?;
    for (case, mut r) in [("stream", g.record(false)?), ("span", g.record_span()?)] {
        r.dispatch(
            &k,
            [96 * 16, 1, 1],
            &Stream {
                src: src.addr,
                dst: dst.addr,
                n16: (size / 16) as u32,
                pad: 0,
            },
        );
        measure(&g, &r.finish()?, case, cpu)?;
    }
    g.destroy_kernel(k);
    g.free(src);
    g.free(dst);
    Ok(())
}

#[test]
fn nearest_rank() {
    assert_eq!(
        quantiles((1..=2000).rev().map(f64::from).collect()),
        [1000., 1900., 1980.]
    );
}
