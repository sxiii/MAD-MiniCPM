//! Keep at most one turn's worth of normalized pixels queued per request.
//! Beyond that, retain the original validated bytes (bounded by the HTTP body)
//! and reconstruct one image at a time on embedding cache misses.
use image::ImageDecoder;
use std::borrow::Cow;
use vision::{Config, Grid, prep};

const MAX_PIXELS: u64 = 100_000_000;

pub(crate) fn decoder(bytes: &[u8]) -> Result<impl ImageDecoder + '_, String> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("cannot read the image: {e}"))?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_PIXELS * 4);
    reader.limits(limits);
    let decoder = reader
        .into_decoder()
        .map_err(|e| format!("cannot decode the image: {e}"))?;
    let (w, h) = decoder.dimensions();
    if w == 0
        || h == 0
        || u64::from(w) * u64::from(h) > MAX_PIXELS
        || decoder.total_bytes() > MAX_PIXELS * 4
    {
        return Err(format!("an image of {w} x {h} pixels is not accepted"));
    }
    Ok(decoder)
}

pub(crate) fn preprocess(
    cfg: &Config,
    decoder: impl ImageDecoder,
    grid: Grid,
) -> Result<prep::Pixels, String> {
    let (w, h) = decoder.dimensions();
    let rgb = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("cannot decode the image: {e}"))?
        .into_rgb8();
    let align = cfg.align() as u32;
    Ok(prep::preprocess_to(
        cfg,
        rgb.as_raw(),
        w,
        h,
        grid.nx * align,
        grid.ny * align,
    ))
}

/// The largest single tile (in 14×14 patches) the server's MiniCPM-V tower is built for.
pub const MAX_TILE_PATCHES: u32 = 2048;

pub enum ImagePixels {
    Ready(prep::Pixels),
    Encoded {
        grid: Grid,
        cfg: Config,
        bytes: Vec<u8>,
    },
    /// MiniCPM-V 4.7: one image as a canvas chunk — the original bytes plus the slice
    /// plan; the tiles are resized and normalised on demand ([`Self::get_tiles`]).
    Canvas {
        plan: vision::minicpmv::SlicePlan,
        cfg: vision::minicpmv::Config47,
        bytes: Vec<u8>,
    },
}

impl ImagePixels {
    pub fn grid(&self) -> Grid {
        match self {
            Self::Ready(px) => px.grid,
            Self::Encoded { grid, .. } => *grid,
            // a canvas is not a grid: a virtual one whose token count is the prompt's cells
            Self::Canvas { plan, cfg, .. } => Grid {
                nx: plan.prompt_cells(cfg) as u32,
                ny: 1,
            },
        }
    }

    pub(crate) fn get(&self) -> Result<Cow<'_, prep::Pixels>, String> {
        match self {
            Self::Ready(px) => Ok(Cow::Borrowed(px)),
            Self::Encoded { grid, cfg, bytes } => {
                preprocess(cfg, decoder(bytes)?, *grid).map(Cow::Owned)
            }
            Self::Canvas { .. } => {
                Err("a canvas image is encoded tile by tile".into())
            }
        }
    }

    /// The tower's inputs: one normalised `Pixels` per tile, chunk order (overview first,
    /// then the slices row-major) — the same resize and normalisation the reference oracle
    /// uses (`reference::minicpmv_vit`), with `vision::prep::resize` as its source.
    pub(crate) fn get_tiles(&self) -> Result<Vec<prep::Pixels>, String> {
        let Self::Canvas { plan, cfg, bytes } = self else {
            return self.get().map(|px| vec![px.into_owned()]);
        };
        let dec = decoder(bytes)?;
        let rgb = image::DynamicImage::from_decoder(dec)
            .map_err(|e| format!("cannot read the image: {e}"))?
            .into_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let sizes = std::iter::once(plan.overview)
            .chain(plan.slices.iter().map(|s| vision::minicpmv::Size { w: s.w, h: s.h }))
            .collect::<Vec<_>>();
        let mut out = Vec::with_capacity(sizes.len());
        for (ti, size) in sizes.into_iter().enumerate() {
            let resized = if ti == 0 {
                prep::resize(rgb.as_raw(), w, h, size.w, size.h)
            } else {
                // resize to the refined image, then crop this slice out of it (as mtmd does)
                let s = plan.slices[ti - 1];
                let refined = prep::resize(rgb.as_raw(), w, h, plan.refined.w, plan.refined.h);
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
            let mut data = vec![0f32; resized.len()];
            for (o, p) in data.chunks_exact_mut(3).zip(resized.chunks_exact(3)) {
                for ch in 0..3 {
                    o[ch] = (p[ch] as f32 / 255.0 - cfg.mean[ch]) / cfg.std[ch];
                }
            }
            out.push(prep::Pixels {
                grid: Grid {
                    nx: (size.w / cfg.align()) as u32,
                    ny: (size.h / cfg.align()) as u32,
                },
                w: size.w,
                h: size.h,
                data,
            });
        }
        Ok(out)
    }
}
