//! The vision tower beside the language model (TODO V7): loaded with the model, its weights in host
//! memory, its scratch borrowed from the decoder's prefill scratch, and a small cache of embeddings so a
//! conversation's images are encoded once.

use crate::worker::{Failure, ImageInput};
use engine::decode::Decoder;
use engine::spec::ImageCells;
use engine::vit::{Home, Vit};
use gpu::{Gpu, Heap};
use std::sync::Arc;
use std::time::Instant;

/// `--mmproj` and the largest image the tower is built for.
#[derive(Clone)]
pub struct VisionOptions {
    pub mmproj: std::path::PathBuf,
    pub max_tokens: u32,
    /// Device heap left free when the tower's weights are put on the card (`--vision-reserve`): what
    /// the free heap holds beyond it is filled with weight tiles, the rest is streamed.
    pub reserve: u64,
}

/// Embeddings kept: 64 images of 1024 tokens are 0.5 GB of host memory.
const CACHE_BYTES: usize = 512 << 20;

/// One image's embeddings `[cells][2048]`.
pub type Rows = Arc<Vec<f32>>;

pub struct Tower {
    kind: TowerKind,
    /// (content id, rows), least recently used first.
    cache: Vec<(u64, Rows)>,
}

/// Which tower the mmproj describes (its `clip.projector_type`).
enum TowerKind {
    /// Qwen3-VL: one resized grid per image, encoded through the decoder's prefill scratch.
    Grid(Vit),
    /// MiniCPM-V 4.7: a canvas chunk — every tile through the SoViT tower, suffix rows between.
    Canvas {
        vit: engine::vit47::Vit47,
        sep: Vec<Vec<f32>>,
    },
}

impl Tower {
    /// Loads the tower; the decoder's prefill scratch must be allocated and large enough for an image.
    /// `dec` is `None` for the MiniCPM engine (its canvas tower keeps its own buffers and never
    /// touches the Qwen4 decoder); the grid kind refuses `None`.
    pub fn load(g: &Gpu, dec: Option<&Decoder>, opt: &VisionOptions) -> Result<Tower, Failure> {
        let t = Instant::now();
        let m = model::gguf::Model::open(&opt.mmproj).map_err(|e| {
            Failure::Unavailable(format!("cannot open {}: {e}", opt.mmproj.display()))
        })?;
        if let Ok(cfg) = vision::minicpmv::Config47::from_gguf(&m) {
            let vit = engine::vit47::Vit47::new(g, &m, crate::worker::MAX_TILE_PATCHES)
                .map_err(|e| Failure::Unavailable(format!("cannot load the SoViT tower: {e}")))?;
            let sep = engine::minicpmv_img::Sep::load(&m, cfg.proj).rows().to_vec();
            let (wb, _) = vit.device_bytes();
            eprintln!(
                "engine: MiniCPM-V SoViT tower loaded in {:.2} s ({} MiB of device weights, {:?} cfg)",
                t.elapsed().as_secs_f64(),
                wb >> 20,
                cfg
            );
            return Ok(Tower {
                kind: TowerKind::Canvas { vit, sep },
                cache: Vec::new(),
            });
        }
        let mut vit = Vit::with_scratch(g, &m, opt.max_tokens, Home::Stream, false)
            .map_err(|e| Failure::Unavailable(format!("cannot load the vision tower: {e}")))?;
        let Some(dec) = dec else {
            vit.destroy(g);
            return Err(Failure::Unavailable(
                "the qwen3vl grid tower needs the Qwen4 engine's decoder".into(),
            ));
        };
        let have = dec.prefill_scratch().map_or(0, |b| b.size);
        if have < vit.scratch_bytes() {
            let need = vit.scratch_bytes();
            vit.destroy(g);
            return Err(Failure::Unavailable(format!(
                "images of {} tokens need {need} bytes of scratch, the prefill scratch has {have}: lower --image-max-tokens",
                opt.max_tokens
            )));
        }
        // Weight tiles on the card as far as the free heap goes beyond the reserve (TODO V11): the
        // decoder has allocated everything it ever will, so what is free now stays free of the engine.
        // A failure leaves the tower streaming everything.
        let free = g.budget(Heap::Device).map_or(0, |b| b.free());
        let budget = free.saturating_sub(opt.reserve.max(gpu::DEVICE_KEEP));
        let on_card = vit.keep_on_card(g, budget).unwrap_or_else(|e| {
            eprintln!("engine: vision weights stay in host memory: {e}");
            0
        });
        eprintln!(
            "engine: vision tower loaded in {:.2} s ({} MiB of parameters and {} of {} MiB of weights on the card ({} MiB of device heap were free, reserve {}), the rest streamed from host memory, scratch {} of the prefill scratch's {} MiB)",
            t.elapsed().as_secs_f64(),
            (vit.device_bytes().0 - on_card) >> 20,
            on_card >> 20,
            vit.weight_bytes() >> 20,
            free >> 20,
            opt.reserve >> 20,
            vit.scratch_bytes() >> 20,
            have >> 20
        );
        Ok(Tower {
            kind: TowerKind::Grid(vit),
            cache: Vec::new(),
        })
    }

    /// The embedding rows of `images`, encoding what the cache does not hold. Returns the rows in order,
    /// how many were encoded and the seconds that took. Encoding overwrites the prefill scratch: a
    /// sequence that still has state there (a prompt cancelled between two chunks: the hidden row
    /// its next chunk starts from) gets that state moved out first and goes on as before.
    /// `dec` is `None` for the MiniCPM engine (the canvas kind never needs it).
    pub fn rows(
        &mut self,
        g: &Gpu,
        mut dec: Option<&mut Decoder>,
        images: &[ImageInput],
        cache_prompt: bool,
    ) -> Result<(Vec<Rows>, usize, f64), Failure> {
        let t = Instant::now();
        let (out, encoded) = cached_rows(&mut self.cache, images, cache_prompt, |im| {
            let fatal = |e: gpu::Error| Failure::Internal(e.to_string());
            match &mut self.kind {
                TowerKind::Canvas { vit, sep } => {
                    // the SoViT tower keeps its own buffers: no prefill-scratch dance
                    let tiles = im.px.get_tiles().map_err(Failure::Unavailable)?;
                    let mut rows = Vec::with_capacity(tiles.len());
                    for px in &tiles {
                        rows.push(vit.encode(g, px).map_err(fatal)?);
                    }
                    let (plan, cfg) = match &im.px {
                        crate::worker::ImagePixels::Canvas { plan, cfg, .. } => (plan, cfg),
                        _ => return Err(Failure::Internal("a canvas tower met a grid image".into())),
                    };
                    Ok(vision::minicpmv::canvas_rows(cfg, &rows, &plan.suffixes(), sep))
                }
                TowerKind::Grid(vit) => {
                    // `dec` is captured by the closure; reborrow it instead of moving it out
                    let Some(dec) = dec.as_mut() else {
                        return Err(Failure::Internal(
                            "the qwen3vl grid tower needs the Qwen4 engine's decoder".into(),
                        ));
                    };
                    let px = im.px.get().map_err(Failure::Unavailable)?;
                    dec.chunk_row_keep().map_err(fatal)?;
                    let work = dec.prefill_scratch().expect("prefill scratch");
                    Ok(vit.encode_in(g, &px, false, work).map_err(fatal)?.0)
                }
            }
        })?;
        Ok((out, encoded, t.elapsed().as_secs_f64()))
    }

    pub fn destroy(self, g: &Gpu) {
        match self.kind {
            TowerKind::Grid(vit) => vit.destroy(g),
            TowerKind::Canvas { vit, .. } => vit.destroy(g),
        }
    }
}


fn cached_rows(
    shared: &mut Vec<(u64, Rows)>,
    images: &[ImageInput],
    cache_prompt: bool,
    mut encode: impl FnMut(&ImageInput) -> Result<Vec<f32>, Failure>,
) -> Result<(Vec<Rows>, usize), Failure> {
    let mut out = Vec::with_capacity(images.len());
    let mut encoded = 0;
    // Cold requests neither consult nor populate the shared embedding cache.
    let mut private = Vec::new();
    let cache = if cache_prompt { shared } else { &mut private };
    for im in images {
        if let Some(i) = cache.iter().position(|e| e.0 == im.id) {
            let e = cache.remove(i);
            out.push(e.1.clone());
            cache.push(e);
            continue;
        }
        let rows = Arc::new(encode(im)?);
        encoded += 1;
        out.push(rows.clone());
        cache.push((im.id, rows));
        while cache.iter().map(|e| e.1.len() * 4).sum::<usize>() > CACHE_BYTES && cache.len() > 1 {
            cache.remove(0);
        }
    }
    Ok((out, encoded))
}

/// `images` with their rows as the engine takes them. A canvas image brings the positions
/// [`expand`] computed when the prompt was laid out.
pub fn cells<'a>(images: &'a [ImageInput], rows: &'a [Rows]) -> Vec<ImageCells<'a>> {
    images
        .iter()
        .zip(rows)
        .map(|(im, r)| ImageCells {
            at: im.at,
            grid: im.px.grid(),
            id: im.id,
            rows: r,
            canvas: match (&im.px, &im.canvas_pos) {
                (crate::worker::ImagePixels::Canvas { plan, cfg, .. }, Some(pos)) => {
                    Some(engine::spec::Canvas {
                        cells: plan.prompt_cells(cfg) as u32,
                        pos,
                        advance: plan.prompt_positions() as u32,
                        grid_x: plan.grid.w as u32,
                        grid_y: plan.grid.h as u32,
                    })
                }
                _ => None,
            },
        })
        .collect()
}

#[test]
fn cold_request_keeps_image_embeddings_private() {
    let image = |id| ImageInput {
        at: 0,
        id,
        canvas_pos: None,
        px: crate::worker::ImagePixels::Ready(vision::prep::Pixels {
            w: 32,
            h: 32,
            grid: vision::Grid { nx: 1, ny: 1 },
            data: vec![],
        }),
    };
    let mut shared = vec![(1, Arc::new(vec![42.]))];
    let (rows, encoded) = cached_rows(&mut shared, &[image(1), image(2), image(1)], false, |im| {
        Ok(vec![im.id as f32])
    })
    .unwrap();
    assert_eq!(encoded, 2);
    assert_eq!(rows[0][0], 1.);
    assert!(Arc::ptr_eq(&rows[0], &rows[2]));
    assert_eq!(shared.len(), 1);
    let (rows, encoded) = cached_rows(&mut shared, &[image(1)], true, |_| unreachable!()).unwrap();
    assert_eq!(encoded, 0);
    assert_eq!(rows[0][0], 42.);
}
