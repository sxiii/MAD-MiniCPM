//! The image inputs (TODO V7): --image-min/max-tokens, --image-strict-max and --mmproj. The tower
//! is built for the largest image whose scratch fits the prefill scratch it borrows: more than
//! --image-max-tokens, which an upscaled image can pass (see `VisionApi::cap`).

use crate::args;

/// The parsed image settings, plus the tower options when --mmproj names a file.
pub struct Plan {
    pub min: u32,
    pub max: u32,
    pub strict_max: bool,
    /// The largest image the tower is built for, in embeddings; 0 without --mmproj.
    pub cap: u32,
    pub options: Option<server::tower::VisionOptions>,
}

fn arg(a: &[String], key: &str) -> Option<String> {
    args::options(a)
        .find(|(k, _)| *k == key)
        .and_then(|(_, v)| v.map(str::to_owned))
}

pub fn plan(a: &[String], ctx: u32) -> Result<Plan, String> {
    let parsed = |key: &str, default: &str| arg(a, key).unwrap_or_else(|| default.to_string());
    // the tokens per image (the llama.cpp route's setting)
    let tokens = |flag: &str| -> Result<u32, String> {
        parsed(flag, "1024")
            .parse()
            .ok()
            .filter(|n| (vision::MIN_TOKENS..=vision::MAX_TOKENS).contains(n))
            .ok_or_else(|| format!("{flag}: a number from 8 to 4096"))
    };
    let (min, max) = (tokens("--image-min-tokens")?, tokens("--image-max-tokens")?);
    if min > max {
        return Err("--image-min-tokens is above --image-max-tokens".into());
    }
    let strict_max = args::options(a).any(|(key, _)| key == "--image-strict-max");
    let options = match arg(a, "--mmproj") {
        None => None,
        Some(p) => {
            let m = model::gguf::Model::open(&p).map_err(|e| e.to_string())?;
            let reserve = parsed("--vision-reserve", "256")
                .parse::<u64>()
                .ok()
                .filter(|&mib| mib <= 1 << 20)
                .ok_or("--vision-reserve: MiB")?
                << 20;
            // MiniCPM-V 4.7's SoViT tower keeps its own buffers (no prefill scratch to fit), and a
            // canvas is bounded by the slice plan's largest chunk — the context is the cap
            if vision::minicpmv::Config47::from_gguf(&m).is_ok() {
                let cap = ctx.min(vision::MAX_TOKENS);
                return Ok(Plan {
                    min,
                    max,
                    strict_max,
                    cap,
                    options: Some(server::tower::VisionOptions {
                        mmproj: p.into(),
                        max_tokens: cap,
                        reserve,
                    }),
                });
            }
            let cfg = vision::Config::from_gguf(&m).map_err(|e| e.to_string())?;
            // Validate against the smaller guaranteed plan before the GPU is opened.
            let chunk = engine::decode::Decoder::prefill_chunk().unwrap_or(1024);
            let room = engine::decode::Decoder::prefill_plan(ctx, chunk).bytes();
            let fits =
                |t: u32| engine::vit::work_bytes(&m, &cfg, t, engine::vit::Home::Stream) <= room;
            let cap = (1..=vision::MAX_TOKENS / 64)
                .rev()
                .map(|k| 64 * k)
                .find(|&t| fits(t))
                .unwrap_or(0);
            if cap < max {
                return Err(format!(
                    "--image-max-tokens {max}: the prefill scratch ({} MiB) has room for images of {cap} tokens",
                    room >> 20
                ));
            }
            Some(server::tower::VisionOptions {
                mmproj: p.into(),
                max_tokens: cap,
                reserve,
            })
        }
    };
    Ok(Plan {
        min,
        max,
        strict_max,
        cap: options.as_ref().map(|o| o.max_tokens).unwrap_or(0),
        options,
    })
}
