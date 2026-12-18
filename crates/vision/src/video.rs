//! A video as the model takes it (`research/01-model-spec.md` §13.4): frames sampled at 2 per second,
//! one frame size for all of them, pairs of frames through the tower, a time stamp before every pair.
//! llama.cpp's mtmd is the reference for every number here (`tools/mtmd/mtmd.cpp`, `mtmd-helper.cpp`,
//! `mtmd-image.cpp`); the oracle's clips (`tools/vision/refs-video.sh`) are the tests.

use crate::{Config, Grid, prep};

/// Token id upstream stores and hashes (PLE) for a video cell: `<|video_pad|>`. llama.cpp uses
/// [`crate::IMAGE_PAD`] for every embedding cell (§13.4's table).
pub const VIDEO_PAD: u32 = 248057;
/// Frames sampled per second of video.
pub const FPS: f64 = 2.0;
pub const MIN_FRAMES: u32 = 4;
pub const MAX_FRAMES: u32 = 768;
/// Pixels over all frames of a video (`video_preprocessor_config.json`: shortest_edge, longest_edge).
pub const MIN_PIXELS: f64 = 4096.0;
pub const MAX_PIXELS: f64 = 25_165_824.0;

/// Source frames a video of `n_src` frames at `fps` is read at: `round(linspace(0, n_src - 1, n))`,
/// half to even, with `n` = 2 per second, at least 4, at most 768, never more than there are.
pub fn sample(n_src: u32, fps: f32) -> Vec<u32> {
    assert!(n_src > 0 && fps > 0.0);
    let n = ((n_src as f64 / fps as f64 * FPS) as i64).clamp(MIN_FRAMES as i64, MAX_FRAMES as i64);
    let n = n.min(n_src as i64) as u32;
    let step = if n > 1 {
        (n_src - 1) as f64 / (n - 1) as f64
    } else {
        0.0
    };
    (0..n)
        .map(|i| (i as f64 * step).round_ties_even() as u32)
        .collect()
}

/// The size every one of `n` sampled frames of a `w × h` video is brought to (mtmd's `smart_resize` with
/// the video budget; multiples of 32).
pub fn frame_size(n: u32, w: u32, h: u32) -> (u32, u32) {
    let f = 32.0f64;
    let (mut hh, mut ww) = (h as f64, w as f64);
    if hh < f || ww < f {
        let scale = (f / hh).max(f / ww);
        hh = (hh * scale).trunc();
        ww = (ww * scale).trunc();
    }
    let t_bar = (n as f64 / 2.0).round_ties_even() * 2.0;
    let (mut h_bar, mut w_bar) = (
        (hh / f).round_ties_even() * f,
        (ww / f).round_ties_even() * f,
    );
    if t_bar * h_bar * w_bar > MAX_PIXELS {
        let beta = (n as f64 * hh * ww / MAX_PIXELS).sqrt();
        h_bar = (hh / beta / f).floor() * f;
        w_bar = (ww / beta / f).floor() * f;
    } else if t_bar * h_bar * w_bar < MIN_PIXELS {
        let beta = (MIN_PIXELS / (n as f64 * hh * ww)).sqrt();
        h_bar = (hh * beta / f).ceil() * f;
        w_bar = (ww * beta / f).ceil() * f;
    }
    (w_bar.max(f) as u32, h_bar.max(f) as u32)
}

/// Frame pairs of `n` sampled frames; an odd last frame is a pair of its own.
pub fn pairs(n: u32) -> u32 {
    n.div_ceil(2)
}

/// The text before pair `k`: the midpoint of the pair's source times, `<%.1f seconds>` (the divisions
/// in f32 and the mean in f64, as mtmd computes it).
pub fn stamp(idx: &[u32], fps: f32, k: usize) -> String {
    let (first, last) = (2 * k, (2 * k + 1).min(idx.len() - 1));
    let t = (idx[first] as f32 / fps + idx[last] as f32 / fps) as f64 / 2.0;
    format!("<{t:.1} seconds>")
}

/// The token ids of a stamp: `<`, one token per digit, `.`, a digit, ` seconds`, `>` (checked against
/// the tokenizer's output in the oracle's sequences, 0.2 … 399.2).
pub fn stamp_tokens(stamp: &str) -> Vec<u32> {
    let inner = stamp
        .strip_prefix('<')
        .and_then(|s| s.strip_suffix(" seconds>"))
        .unwrap_or_else(|| panic!("not a stamp: {stamp}"));
    let mut ids = vec![27];
    for c in inner.chars() {
        ids.push(match c {
            '0'..='9' => 15 + c as u32 - '0' as u32,
            '.' => 13,
            _ => panic!("not a stamp: {stamp}"),
        });
    }
    ids.extend([6283, 29]);
    ids
}

/// One frame for the tower: rounded to multiples of 32 per edge (mtmd's `preprocess_video_frame`; a
/// frame at [`frame_size`] is taken as it is) and normalised.
pub fn preprocess_frame(cfg: &Config, rgb: &[u8], w: u32, h: u32) -> prep::Pixels {
    let a = cfg.align() as u32;
    let to = |v: u32| a.max((v as f64 / a as f64).round_ties_even() as u32 * a);
    prep::preprocess_to(cfg, rgb, w, h, to(w), to(h))
}

/// The grid of a frame pair of a video whose frames are `w × h` after [`frame_size`].
pub fn grid(w: u32, h: u32) -> Grid {
    Grid {
        nx: w / 32,
        ny: h / 32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_and_stamps() {
        // the oracle's clips (refs/video/*/cfg.txt, media.txt)
        let s = sample(24, 8.0);
        assert_eq!(s, [0, 5, 9, 14, 18, 23]);
        assert_eq!(
            (0..3).map(|k| stamp(&s, 8.0, k)).collect::<Vec<_>>(),
            ["<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"]
        );
        let s = sample(20, 8.0);
        assert_eq!(s, [0, 5, 10, 14, 19]); // 9.5 → 10: half to even
        assert_eq!(pairs(5), 3);
        assert_eq!(stamp(&s, 8.0, 2), "<2.4 seconds>"); // the odd last frame alone
        let s = sample(800, 2.0);
        assert_eq!((s.len(), s[1], s[767]), (768, 1, 799));
        assert_eq!(stamp(&s, 2.0, 0), "<0.2 seconds>"); // 0.25: half to even
        assert_eq!(stamp(&s, 2.0, 383), "<399.2 seconds>");
        assert_eq!(sample(16, 8.0), [0, 5, 10, 15]); // 2 s: the lower limit of 4 frames
        assert_eq!(sample(3, 30.0), [0, 1, 2]); // never more frames than there are
        assert_eq!(
            stamp_tokens("<399.2 seconds>"),
            [27, 18, 24, 24, 13, 17, 6283, 29]
        );
    }

    #[test]
    fn sizes() {
        assert_eq!(frame_size(6, 160, 96), (160, 96));
        assert_eq!(frame_size(768, 64, 32), (64, 32));
        assert_eq!(frame_size(4, 384, 256), (384, 256));
        // rounded to multiples of 32
        assert_eq!(frame_size(8, 1000, 620), (992, 608));
        // over the budget: 768 frames of 1920 × 1080 keep 25,165,824 pixels in all
        let (w, h) = frame_size(768, 1920, 1080);
        assert_eq!((w % 32, h % 32), (0, 0));
        assert!(768 * w as u64 * h as u64 <= 25_165_824 && w > h);
        // an edge below 32 is scaled up first
        assert_eq!(frame_size(4, 16, 64).0, 32);
    }
}
