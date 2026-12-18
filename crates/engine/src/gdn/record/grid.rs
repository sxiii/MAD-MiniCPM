//! Benchmark grids change only one GDN dispatch at a time.
use super::*;

pub(super) enum Grid {
    Delta(u32),
    Norm(u32),
}

pub(super) fn build(gpu: &Gpu, name: &str) -> Result<(Kernel, Grid)> {
    if let Some(wg) = norm_shape(name) {
        let k = gpu.kernel("gdn_gnorm", kernels::XP_GDN_GNORM, 32, &[wg])?;
        return Ok((k, Grid::Norm(4096 / wg)));
    }
    let (wg, rows) = delta_shape(name)?;
    let k = gpu.kernel("gdn_delta_win", kernels::XP_GDN_DELTA_WIN, 32, &[wg, rows])?;
    Ok((k, Grid::Delta(128 / ((wg / 32) * rows))))
}

fn norm_shape(name: &str) -> Option<u32> {
    match name {
        "norm256" => Some(256),
        "norm512" => Some(512),
        "norm1024" => Some(1024),
        _ => None,
    }
}

#[test]
fn norm_groups_hold_whole_heads() {
    for wg in [256, 512, 1024] {
        assert_eq!(norm_shape(&format!("norm{wg}")), Some(wg));
        assert_eq!(wg % 128, 0);
        assert_eq!(4096 % wg, 0);
    }
    for bad in ["norm", "norm64", "norm384", "norm2048", "256x2"] {
        assert_eq!(norm_shape(bad), None);
    }
}

fn delta_shape(name: &str) -> Result<(u32, u32)> {
    let shape = name
        .split_once('x')
        .and_then(|(wg, rows)| Some((wg.parse().ok()?, rows.parse().ok()?)));
    match shape {
        Some(pair @ (32 | 64 | 128 | 256, 2 | 4 | 8 | 16)) => Ok(pair),
        _ => Err(gpu::Error::Shader(
            "GDN_WIN expects base, threadsxrows, norm256, norm512 or norm1024".into(),
        )),
    }
}

#[test]
fn delta_shapes_cover_each_head_exactly() {
    for wg in [32, 64, 128, 256] {
        for rows in [2, 4, 8, 16] {
            let shape = delta_shape(&format!("{wg}x{rows}")).unwrap();
            assert_eq!(shape, (wg, rows));
            assert_eq!(128 % ((wg / 32) * rows), 0);
        }
    }
    for bad in ["", "256", "0x2", "32x0", "64x3", "512x16", "32x2x4"] {
        assert!(delta_shape(bad).is_err());
    }
}
