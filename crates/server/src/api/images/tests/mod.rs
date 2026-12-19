use super::*;
use super::shield::PAD;
mod turns;

#[test]
fn base64_decodes() {
    assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
    assert_eq!(base64("aGVs\nbG8").unwrap(), b"hello");
    assert_eq!(base64("-_8=").unwrap(), [0xfb, 0xff]);
    assert!(base64("a*b").is_none());
}

#[test]
fn shield_tells_text_pads_from_the_templates() {
    let plain = [serde_json::json!({"role": "user", "content": "hi"})];
    assert!(Shield::of(&plain, None).is_none());
    let mut p = format!("a{PAD}b{PAD}");
    assert_eq!(Shield::lift(None, &mut p), [true, true]);
    // the first stand-in is taken by the request itself
    let msgs = [
        serde_json::json!({"role": "tool", "content": [{"type": "text",
        "text": format!("x {PAD} <|text_image_pad_0|> {PAD}")}], format!("k{PAD}"): 1}),
    ];
    let sh = Shield::of(&msgs, None).unwrap();
    assert_eq!(sh.stand_in, "<|text_image_pad_1|>");
    let v = sh.value(&msgs[0]);
    assert!(!v.to_string().contains(PAD));
    // as a template would write it: an image part, the text, another image part
    let text = v["content"][0]["text"].as_str().unwrap();
    let mut p = format!("<|vision_start|>{PAD}<|vision_end|>{text}{PAD}!");
    assert_eq!(Shield::lift(Some(&sh), &mut p), [true, false, false, true]);
    assert_eq!(
        p,
        format!("<|vision_start|>{PAD}<|vision_end|>x {PAD} <|text_image_pad_0|> {PAD}{PAD}!")
    );
    let tools = serde_json::json!([{"function": {"description": PAD}}]);
    assert!(Shield::of(&plain, Some(&tools)).is_some());
}

/// A canvas image: ird around the cells, the chunk's positions from the first
/// cell's position, and a virtual grid whose token count is the prompt's cells.
#[test]
fn canvas_expand_wraps_and_positions() {
    use vision::minicpmv::{slice_plan, Config47, Size};
    let cfg = Config47 {
        patch: 14,
        image_size: 448,
        width: 1152,
        ff: 4304,
        layers: 27,
        heads: 16,
        head_dim: 72,
        proj: 2048,
        scale_factor: 4,
        max_slice: 9,
        insert_lid: 6,
        eps: 1e-6,
        mean: [0.5; 3],
        std: [0.5; 3],
    };
    let plan = slice_plan(&cfg, Size { w: 448, h: 448 });
    let px = ImagePixels::Canvas {
        plan,
        cfg: cfg.clone(),
        bytes: vec![1, 2, 3],
    };
    let (out, inputs) = expand(vec![1u32, IMAGE_PAD, 2], vec![(px, 42)], &[true]).unwrap();
    // [1, ird, 8×8 cells + the </image> row, /ird, 2]
    assert_eq!(out, {
        let mut v = vec![1, vision::VISION_START];
        v.extend(std::iter::repeat_n(IMAGE_PAD, 65));
        v.extend([vision::VISION_END, 2]);
        v
    });
    let im = &inputs[0];
    assert_eq!(im.at, 2); // the first cell, after the ird
    assert_eq!(im.id, 42);
    assert_eq!(im.px.grid().tokens(), 65);
    // pos_0 = 2: the ird at 1 shares the origin; 8×8 cells then the </image> row
    let pos = im.canvas_pos.as_ref().unwrap();
    assert_eq!(pos[0], [2, 1, 1]);
    assert_eq!(pos[8], [2, 2, 1]);
    assert_eq!(pos[63], [2, 8, 8]);
    assert_eq!(pos[64], [3; 3]);
}
