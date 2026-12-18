//! Test-only layouts. Keep pipelines alive while recordings may reference them.

use super::*;

#[derive(Default)]
pub(in crate::attn) struct Trials {
    kernels: Vec<(String, Kernel, Grid)>,
    active: Option<usize>,
    tier: (u32, u32),
    rings: Vec<(Grid, (u32, u32), Kernel)>,
    trace: [std::sync::OnceLock<()>; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Grid {
    Sparse(u32, u32),
    Score(u32, u32),
    Topk(u32, u32),
}

impl Grid {
    fn parse(name: &str) -> Result<Self> {
        let shape = name.split_once('x').and_then(|(wg, param)| {
            Some((
                wg.get(..1)?,
                wg.get(1..)?.parse().ok()?,
                param.parse().ok()?,
            ))
        });
        match shape {
            Some(("s", wg @ (64 | 128 | 256), ahead @ (0 | 2 | 4))) => Ok(Self::Sparse(wg, ahead)),
            Some(("i", wg @ (64 | 128 | 256), n @ (4 | 8 | 16))) => Ok(Self::Score(wg, n)),
            Some(("t", wave @ (32 | 64), loads @ (4 | 8 | 16 | 32))) => Ok(Self::Topk(wave, loads)),
            _ => Err(gpu::Error::Shader(
                "ATTN_GRID expects base, s<threads>x<ahead> i<threads>x<blocks> or t<wave>x<loads>"
                    .into(),
            )),
        }
    }
}

impl Trials {
    pub(super) fn select(&mut self, gpu: &Gpu, name: &str) -> Result<()> {
        self.active = if name == "base" {
            None
        } else if let Some(i) = self.kernels.iter().position(|k| k.0 == name) {
            Some(i)
        } else {
            let grid = Grid::parse(name)?;
            let kernel = match grid {
                Grid::Sparse(wg, ahead) => gpu.kernel(
                    "attn_sparse",
                    kernels::XP_SPARSE_GRID,
                    32,
                    &[1, 0, 0, ahead, wg],
                )?,
                Grid::Topk(wave, loads) => {
                    gpu.kernel("attn_topk", kernels::XP_TOPK_GRID, wave, &[loads])?
                }
                Grid::Score(wg, n) => {
                    gpu.kernel("attn_score", kernels::XP_SCORE_GRID, 32, &[wg, n])?
                }
            };
            self.kernels.push((name.to_owned(), kernel, grid));
            Some(self.kernels.len() - 1)
        };
        self.set_tier(gpu, self.tier.0, self.tier.1)
    }

    // The grid can be selected before the decoder knows the ring dimensions.
    pub(in crate::attn) fn set_tier(&mut self, gpu: &Gpu, hot: u32, slots: u32) -> Result<()> {
        let tier = (hot, slots);
        if hot != 0
            && let Some(i) = self.active
            && let g @ Grid::Sparse(wg, ahead) = self.kernels[i].2
            && !self.rings.iter().any(|r| (r.0, r.1) == (g, tier))
        {
            let k = gpu.kernel(
                "attn_sparse",
                kernels::XP_SPARSE_GRID,
                32,
                &[1, hot, slots, ahead, wg],
            )?;
            self.rings.push((g, tier, k));
        }
        self.tier = tier;
        Ok(())
    }

    pub(in crate::attn) fn sparse(&self, ring: bool) -> Option<&Kernel> {
        let (name, plain, g) = &self.kernels[self.active?];
        let Grid::Sparse(..) = g else { return None };
        let kernel = if ring {
            let entry = self
                .rings
                .iter()
                .find(|r| (r.0, r.1) == (*g, self.tier))
                .expect("missing tiered sparse trial");
            &entry.2
        } else {
            plain
        };
        self.trace[ring as usize].get_or_init(|| {
            if std::env::var("TUNE_TRACE").as_deref() == Ok("1") {
                eprintln!("record sparse {name} ring={ring} tier={:?}", self.tier);
            }
        });
        Some(kernel)
    }

    pub(super) fn topk(&self) -> Option<&Kernel> {
        let (_, k, g) = &self.kernels[self.active?];
        matches!(g, Grid::Topk(..)).then_some(k)
    }

    pub(super) fn score(&self) -> Option<(&Kernel, u32)> {
        let (_, k, g) = &self.kernels[self.active?];
        match *g {
            Grid::Score(wg, n) => Some((k, (wg / 32) * n)),
            _ => None,
        }
    }

    pub(in crate::attn) fn destroy(self, gpu: &Gpu) {
        for (_, _, k) in self.rings {
            gpu.destroy_kernel(k);
        }
        for (_, k, _) in self.kernels {
            gpu.destroy_kernel(k);
        }
    }
}

#[test]
fn attention_grid_limits() {
    assert_eq!(Grid::parse("s128x2").unwrap(), Grid::Sparse(128, 2));
    assert_eq!(Grid::parse("i256x8").unwrap(), Grid::Score(256, 8));
    assert_eq!(Grid::parse("t64x16").unwrap(), Grid::Topk(64, 16));
    for invalid in [
        "t16x8", "t64x3", "s32x2", "s64x8", "s256x1", "i256x0", "i32x16", "256x8", "πx0", "",
    ] {
        assert!(Grid::parse(invalid).is_err());
    }
}
