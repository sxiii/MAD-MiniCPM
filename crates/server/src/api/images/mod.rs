//! Image parts of a chat request (TODO V7): from `image_url` to preprocessed pixels, and their cells in
//! the prompt.
//!
//! Accepted: `{"type": "image_url", "image_url": {"url": U}}` (or `"image_url": U`) with `U` a
//! `data:<mime>;base64,<data>` URI or bare base64; PNG, JPEG, WebP, GIF (first frame) and BMP. Nothing
//! is fetched: an `http(s)://` or `file://` URL is refused. The chat template renders an image part as
//! `<|vision_start|><|image_pad|><|vision_end|>`; after tokenization each pad becomes the image's
//! `nx · ny` cells (`research/01` §13.3).

use super::*;
use crate::worker::{ImageInput, ImagePixels, pixels};
use image::ImageDecoder;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::LazyLock;
use vision::{IMAGE_PAD, prep};

/// 192 MiB of normalized RGB32 pixels at 32 x 32 per embedding.
const MAX_IMAGE_CELLS: u32 = 16384;

/// Which tower the mmproj describes: the qwen3vl single grid, or the MiniCPM-V 4.7 canvas.
pub enum VisionTower {
    Grid(vision::Config),
    Canvas(vision::minicpmv::Config47),
}

/// What the API side needs of the vision tower: its geometry and the token limits per image.
pub struct VisionApi {
    pub tower: VisionTower,
    pub min_tokens: u32,
    pub max_tokens: u32,
    /// Fit oversize grids within the configured maximum before checking tower capacity.
    pub strict_max: bool,
    /// The largest image the tower is built for, in embeddings. Above `max_tokens`: an image below
    /// `min_tokens` is scaled up with both sides rounded up to whole cells, which can pass `max_tokens`
    /// (1000 × 620 at 1024 / 1024 gives 41 × 26 = 1066; a long strip far more), as in llama.cpp.
    /// For a canvas: the largest chunk, suffix rows included.
    pub cap: u32,
}

fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            _ => return None,
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

/// Process-local identity of the pixels the tower will see.
fn content_id(px: &prep::Pixels) -> u64 {
    static KEYS: LazyLock<RandomState> = LazyLock::new(RandomState::new);
    let mut h = KEYS.build_hasher();
    h.write_usize(px.w);
    h.write_usize(px.h);
    for v in &px.data {
        h.write_u32(v.to_bits());
    }
    h.finish()
}

struct Budget {
    turn: u32,
    context: usize,
    ready: u32,
}

impl Budget {
    // Check both limits before allocating the resized pixels.
    fn reserve(&mut self, cells: u32) -> Result<bool, ApiError> {
        self.turn = self.turn.checked_sub(cells).ok_or_else(|| {
            ApiError::bad(format!(
                "images exceed {MAX_IMAGE_CELLS} embeddings per turn"
            ))
        })?;
        self.context = self
            .context
            .checked_sub(cells as usize)
            .ok_or_else(|| ApiError {
                status: StatusCode::BAD_REQUEST,
                kind: "exceed_context_size_error",
                msg: "images exceed the model context".into(),
            })?;
        if let Some(left) = self.ready.checked_sub(cells) {
            self.ready = left;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

fn load(v: &VisionApi, part: &Value, budget: &mut Budget) -> Result<(ImagePixels, u64), ApiError> {
    let url = part
        .get("image_url")
        .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
        .ok_or_else(|| ApiError::bad("an image_url part needs \"image_url\": {\"url\": ...}"))?;
    if ["http://", "https://", "file://"]
        .iter()
        .any(|p| url.starts_with(p))
    {
        return Err(ApiError::bad(
            "image URLs are not fetched: send the image as a data: URI (base64)",
        ));
    }
    let data = match url.strip_prefix("data:") {
        Some(rest) => rest
            .split_once(";base64,")
            .map(|(_, d)| d)
            .ok_or_else(|| ApiError::bad("a data: URI must be base64 encoded"))?,
        None => url,
    };
    let bytes = base64(data).ok_or_else(|| ApiError::bad("the image is not valid base64"))?;
    let (w, h) = pixels::decoder(&bytes)
        .map_err(ApiError::bad)?
        .dimensions();
    if let VisionTower::Canvas(cfg) = &v.tower {
        return load_canvas(v, cfg, w as usize, h as usize, bytes, budget);
    }
    let decoder = pixels::decoder(&bytes).map_err(ApiError::bad)?;
    let VisionTower::Grid(cfg) = &v.tower else {
        unreachable!("the canvas returned above")
    };
    // Bound the resize and the accumulated inputs before decoding or allocating pixels.
    let align = cfg.align() as u32;
    let (wo, ho) = if v.strict_max {
        prep::capped_target_size(w, h, align, v.min_tokens, v.max_tokens).ok_or_else(|| {
            ApiError::bad(format!(
                "the aspect ratio of {w} x {h} cannot fit the strict limit of {} image tokens",
                v.max_tokens
            ))
        })?
    } else {
        prep::target_size(w, h, align, v.min_tokens, v.max_tokens)
    };
    let (nx, ny) = (wo / align, ho / align);
    let cells = u64::from(nx) * u64::from(ny);
    if cells > u64::from(v.cap) {
        return Err(ApiError::bad(format!(
            "the image ({w} x {h}) becomes {} x {} = {} embeddings, more than the {} this server takes per image",
            nx, ny, cells, v.cap
        )));
    }
    let ready = budget.reserve(cells as u32)?;
    let grid = vision::Grid { nx, ny };
    let px = pixels::preprocess(cfg, decoder, grid).map_err(ApiError::bad)?;
    let id = content_id(&px);
    let input = if ready {
        ImagePixels::Ready(px)
    } else {
        ImagePixels::Encoded {
            grid,
            cfg: cfg.clone(),
            bytes,
        }
    };
    Ok((input, id))
}

/// MiniCPM-V 4.7: the slice plan decides the sizes; the original bytes go with the plan and the
/// tiles are rebuilt on a cache miss ([`crate::worker::ImagePixels::get_tiles`]).
fn load_canvas(
    v: &VisionApi,
    cfg: &vision::minicpmv::Config47,
    w: usize,
    h: usize,
    bytes: Vec<u8>,
    budget: &mut Budget,
) -> Result<(ImagePixels, u64), ApiError> {
    use vision::minicpmv::{slice_plan, Size};
    let plan = slice_plan(cfg, Size { w, h });
    // every tile must fit the tower
    let patch = |s: Size| (s.w / cfg.patch) * (s.h / cfg.patch);
    let tiles = std::iter::once(plan.overview)
        .chain(plan.slices.iter().map(|s| Size { w: s.w, h: s.h }))
        .collect::<Vec<_>>();
    if let Some(big) = tiles
        .iter()
        .map(|&s| patch(s))
        .max_by(|a, b| a.cmp(b))
        .filter(|&p| p as u32 > crate::worker::MAX_TILE_PATCHES)
    {
        return Err(ApiError::bad(format!(
            "the image ({w} x {h}) slices into a tile of {big} patches, more than the {} this server takes per tile",
            crate::worker::MAX_TILE_PATCHES
        )));
    }
    let cells = plan.prompt_cells(cfg) as u32;
    if cells > v.cap {
        return Err(ApiError::bad(format!(
            "the image ({w} x {h}) becomes a canvas of {cells} embeddings, more than the {} this server takes per image",
            v.cap
        )));
    }
    budget.reserve(cells)?;
    // the content id: the encoded bytes and the size — stable, and no decode needed here
    let id = engine::minicpmv_img::content_id(w, h, &bytes);
    Ok((
        ImagePixels::Canvas {
            plan,
            cfg: cfg.clone(),
            bytes,
        },
        id,
    ))
}

/// Checks the content parts of `msgs` and returns the images in the order the template renders them
/// (message by message, part by part). Without `vision` an image part is refused.
pub(super) fn collect(
    vision: Option<&VisionApi>,
    msgs: &[Value],
    context: usize,
) -> Result<Vec<(ImagePixels, u64)>, ApiError> {
    let mut images = Vec::new();
    let mut budget = Budget {
        turn: MAX_IMAGE_CELLS,
        context,
        ready: MAX_IMAGE_CELLS,
    };
    for m in msgs {
        for p in m
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            match (p.get("type").and_then(Value::as_str), vision) {
                (Some("text"), _) => {}
                (Some("image_url"), Some(v)) => {
                    images.push(load(v, p, &mut budget)?);
                }
                (Some("image_url"), None) => {
                    return Err(ApiError::bad(
                        "image input is not supported: the server runs without --mmproj (got a part of type \"image_url\")",
                    ));
                }
                _ => {
                    return Err(ApiError::bad(format!(
                        "only text and image_url content is supported (got a part of type {})",
                        p.get("type").unwrap_or(&Value::Null)
                    )));
                }
            }
        }
        // An assistant reply separates input turns. Adjacent messages and
        // tool results in the same turn share a single allowance.
        if m["role"] == "assistant" {
            budget.turn = MAX_IMAGE_CELLS;
        }
    }
    Ok(images)
}


mod shield;
#[cfg(test)]
mod tests;

pub(in crate::api) use shield::Shield;

/// Replaces the pads of `ids` that the template wrote (`template[k]` for the k-th pad) by the cells
/// of the images, in order; a pad typed as text stays one token.
pub(super) fn expand(
    ids: Vec<u32>,
    images: Vec<(ImagePixels, u64)>,
    template: &[bool],
) -> Result<(Vec<u32>, Vec<ImageInput>), ApiError> {
    let pads = ids.iter().filter(|&&t| t == IMAGE_PAD).count();
    let slots = template.iter().filter(|&&t| t).count();
    if pads != template.len() || slots != images.len() {
        return Err(ApiError::bad(format!(
            "the prompt holds {pads} <|image_pad|> tokens ({} in its text, {slots} of them for image parts) for {} images",
            template.len(),
            images.len()
        )));
    }
    let extra: usize = images
        .iter()
        .map(|(px, _)| match px {
            // a canvas chunk: its cells plus the <|vision_start|>/</|vision_end|> pair
            ImagePixels::Canvas { plan, cfg, .. } => plan.prompt_cells(cfg) + 1,
            _ => px.grid().tokens() as usize - 1,
        })
        .sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut inputs = Vec::with_capacity(images.len());
    let mut images = images.into_iter();
    let mut template = template.iter();
    // what earlier canvases saved between their cells and positions
    let mut slack = 0usize;
    for t in ids {
        if t == IMAGE_PAD && *template.next().unwrap() {
            let (px, id) = images.next().unwrap();
            let n = px.grid().tokens() as usize;
            let is_canvas = matches!(px, ImagePixels::Canvas { .. });
            let canvas_pos = if let ImagePixels::Canvas { plan, cfg, .. } = &px {
                // the first cell sits after the <|vision_start|>, which shares the origin
                let pos_0 = (out.len() + 1 - slack) as u32;
                let (p, n_pos) = vision::minicpmv::canvas_pos(plan, cfg, pos_0);
                slack += n - n_pos as usize;
                Some(p)
            } else {
                None
            };
            if is_canvas {
                out.push(vision::VISION_START);
            }
            let at = out.len();
            inputs.push(ImageInput {
                at,
                id,
                px,
                canvas_pos,
            });
            out.resize(out.len() + n, IMAGE_PAD);
            if is_canvas {
                out.push(vision::VISION_END);
            }
        } else {
            out.push(t);
        }
    }
    Ok((out, inputs))
}

