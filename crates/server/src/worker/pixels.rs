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

pub enum ImagePixels {
    Ready(prep::Pixels),
    Encoded {
        grid: Grid,
        cfg: Config,
        bytes: Vec<u8>,
    },
}

impl ImagePixels {
    pub fn grid(&self) -> Grid {
        match self {
            Self::Ready(px) => px.grid,
            Self::Encoded { grid, .. } => *grid,
        }
    }

    pub(crate) fn get(&self) -> Result<Cow<'_, prep::Pixels>, String> {
        match self {
            Self::Ready(px) => Ok(Cow::Borrowed(px)),
            Self::Encoded { grid, cfg, bytes } => {
                preprocess(cfg, decoder(bytes)?, *grid).map(Cow::Owned)
            }
        }
    }
}
