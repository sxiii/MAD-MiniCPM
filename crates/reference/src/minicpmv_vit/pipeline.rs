//! The slicing pipeline as [`super::Vit47`] methods: `forward_image` runs the whole image
//! (slice plan, Pillow-exact resize per tile, normalise, tower), `tile` prepares one tile.

use super::{Tile, Vit47};
use vision::minicpmv::{self, Size};
use vision::prep::Pixels;

impl<'m> Vit47<'m> {
    /// The full pipeline for one image: slice, resize each tile (Pillow-exact), normalise, run.
    /// Returns the overview tile first, then the slices row-major. Traced tensors are labelled
    /// with the tile index.
    pub fn forward_image(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        mut trace: Option<&mut dyn FnMut(usize, &str, &[f32])>,
    ) -> Vec<Tile> {
        assert_eq!(rgb.len(), w * h * 3);
        let plan = minicpmv::slice_plan(&self.cfg, Size { w, h });
        let tiles = std::iter::once(plan.overview)
            .chain(plan.slices.iter().map(|s| Size { w: s.w, h: s.h }))
            .collect::<Vec<_>>();
        tiles
            .into_iter()
            .enumerate()
            .map(|(ti, size)| {
                let px = self.tile(rgb, w, h, &plan, ti);
                let embd = match trace.as_deref_mut() {
                    Some(t) => {
                        let mut tr = |name: &str, x: &[f32]| t(ti, name, x);
                        self.forward(&px, Some(&mut tr))
                    }
                    None => self.forward(&px, None),
                };
                Tile { size, embd }
            })
            .collect()
    }

    /// Tile `ti` (0 = overview): resize the original (overview) or resize-to-refined-then-crop
    /// (slices, as mtmd does), then normalise.
    fn tile(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        plan: &minicpmv::SlicePlan,
        ti: usize,
    ) -> Pixels {
        let c = &self.cfg;
        let resized = if ti == 0 {
            vision::prep::resize(rgb, w, h, plan.overview.w, plan.overview.h)
        } else {
            let s = plan.slices[ti - 1];
            let refined = vision::prep::resize(rgb, w, h, plan.refined.w, plan.refined.h);
            let mut crop = vec![0u8; s.w * s.h * 3];
            for y in 0..s.h {
                for x in 0..s.w {
                    let from = ((s.y + y) * plan.refined.w + s.x + x) * 3;
                    let to = (y * s.w + x) * 3;
                    crop[to..to + 3].copy_from_slice(&refined[from..from + 3]);
                }
            }
            crop
        };
        let size = match ti {
            0 => plan.overview,
            _ => Size {
                w: plan.slices[ti - 1].w,
                h: plan.slices[ti - 1].h,
            },
        };
        assert_eq!(resized.len(), size.w * size.h * 3);
        let mut data = vec![0f32; resized.len()];
        for (o, p) in data.chunks_exact_mut(3).zip(resized.chunks_exact(3)) {
            for ch in 0..3 {
                o[ch] = (p[ch] as f32 / 255.0 - c.mean[ch]) / c.std[ch];
            }
        }
        Pixels {
            grid: vision::Grid {
                nx: size.w as u32 / c.align() as u32,
                ny: size.h as u32 / c.align() as u32,
            },
            w: size.w,
            h: size.h,
            data,
        }
    }
}
