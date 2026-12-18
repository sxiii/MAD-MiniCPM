//! Sessions at their edges (serving audit of 2026-12-10): what a request may cost the sequences it does
//! not continue.
//!
//! 1. `parked_branch` — a request that shares only a prefix with a parked conversation must leave the
//!    rest of that conversation resumable.
//! 2. `image_cancel` — a prompt cancelled between two chunks inside an image keeps what it decoded.
//! 3. `image_near_limit` — a warm image prompt that ends near the context's end: every image cell still
//!    goes through a prefill chunk (cut at a multiple of 64), or the prompt is decoded from its start.
//! 4. `park_refused` — a park that host memory refuses releases no other parked conversation.
//! 5. `scratch_handoff` — the vision tower borrows the prefill scratch while a cancelled prompt still
//!    has its hidden row there: the row is moved out, the sequence goes on.
//! 6. `header_points` — where a prompt's system part ends a chunk ends and its checkpoint is kept: a
//!    second conversation on the same system part starts there; a prompt without tools gets no such
//!    point behind the template's own 13-token system block (TODO TT1).
//!
//! 7. `two_agents_alternate` — two conversations that take turns and grow to 49K tokens each never
//!    start below their own last prompt (TODO MA5: with 24 checkpoints each they passed the shelf's
//!    byte budget at 47K + 54K and one of them was read again at every turn).
//!
//! 8. `two_resident` — a decoder with two resident sequences (TODO MA2): two conversations in turn
//!    switch without a park or a copy, and a seeded mix of appends, retries, edits, stops, cancels and
//!    a third conversation gives every request the logits and tokens of its conversation alone.
//!
//! Q8_0 cells at 65536 (the served format; `KV_Q8=0` for F16), `KV_HOT=4096 KV_SLOTS=2048` for the
//! tiered cache. One test per process:
//! `cargo test -p engine --release --test session_edge <name> -- --ignored --exact --nocapture`

use engine::decode::{Decoder, pf_max};
use engine::sample::SampleParams;
use engine::spec::{Config, Depth, Generated, ImageCells, Session, generate_in};
use engine::weights::{DeviceWeights, load};
use gpu::Gpu;
use reference::dump;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use vision::{Grid, IMAGE_PAD, VISION_END, VISION_START};

const CTX: u32 = 65536;

struct Rig {
    w: model::Weights,
    tok: tokenizer::Tokenizer,
    tpl: template::ChatTemplate,
    eog: [u32; 2],
    cancel: AtomicBool,
    /// A prompt checkpoint every this many tokens (a chunk; the server: two).
    every: std::sync::atomic::AtomicUsize,
}

impl Rig {
    fn new() -> Rig {
        let w = model::Weights::open(gguf::locate::model_path()).unwrap();
        let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
        let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
        let one = |s: &str| tok.encode(s, true)[0];
        let eog = [one("<|im_end|>"), one("<|endoftext|>")];
        Rig {
            w,
            tok,
            tpl,
            eog,
            cancel: AtomicBool::new(false),
            every: (pf_max() as usize).into(),
        }
    }

    fn decoder<'g>(&self, g: &'g Gpu, dw: &DeviceWeights, vision: bool) -> Decoder<'g> {
        let q8 = !std::env::var("KV_Q8").is_ok_and(|v| v == "0");
        let c = &self.w.cfg;
        let hot = engine::attn::kv_hot(CTX, q8);
        Decoder::with_vision(
            g,
            dw,
            CTX,
            c.rms_eps,
            c.rope_freq_base as f32,
            false,
            q8,
            hot,
            vision,
        )
        .unwrap()
    }

    fn chat(&self, user: &str) -> Vec<u32> {
        let msgs = serde_json::json!([{"role": "user", "content": user}]);
        let p = self
            .tpl
            .render(&template::normalize_messages(&msgs), None, None, true)
            .unwrap();
        self.tok.encode(&p, true)
    }

    /// The end of a user turn and the start of the answer.
    fn ask(&self, text: &str) -> Vec<u32> {
        self.tok.encode(
            &format!(
                "<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            ),
            true,
        )
    }

    /// Greedy, depth 2, prefill, a prompt checkpoint every chunk.
    fn go(
        &self,
        dec: &mut Decoder,
        sess: &mut Session,
        ids: &[u32],
        images: &[ImageCells],
        n: usize,
        park: usize,
    ) -> Generated {
        self.go_until(dec, sess, ids, images, n, park, None)
    }

    /// [`Rig::go`] that ends the generation after the round in which `stop` tokens are reached.
    #[allow(clippy::too_many_arguments)]
    fn go_until(
        &self,
        dec: &mut Decoder,
        sess: &mut Session,
        ids: &[u32],
        images: &[ImageCells],
        n: usize,
        park: usize,
        stop: Option<usize>,
    ) -> Generated {
        let mut seen = 0;
        let mut on = |t: &[u32]| {
            seen += t.len();
            stop.is_none_or(|s| seen < s)
        };
        generate_in(
            &self.w,
            dec,
            sess,
            ids,
            None,
            Config {
                n,
                depth: Depth::fixed(2),
                suffix: None,
                images,
                params: SampleParams::greedy(),
                eog: &self.eog,
                tamper: None,
                first_logits: true,
                prompt_window: true,
                prefill: true,
                ckpt_every: self.every.load(Ordering::Relaxed),
                ckpt_gen: 0,
                park,
                on_tokens: Some(&mut on),
                cancel: Some(&self.cancel),
                round_log: false,
            },
        )
        .unwrap()
    }

    /// [`Rig::go`] with the cancel flag set after `secs`.
    fn go_cancelled(
        &self,
        dec: &mut Decoder,
        sess: &mut Session,
        ids: &[u32],
        images: &[ImageCells],
        secs: f64,
    ) -> Generated {
        let r = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_secs_f64(secs));
                self.cancel.store(true, Ordering::Relaxed);
            });
            self.go(dec, sess, ids, images, 8, 0)
        });
        self.cancel.store(false, Ordering::Relaxed);
        r
    }
}

/// First-token logits that differ in their bits, and whether the tokens are the same.
fn same(a: &Generated, b: &Generated) -> (usize, bool) {
    let (la, lb) = (
        a.first_logits.as_ref().unwrap(),
        b.first_logits.as_ref().unwrap(),
    );
    let d = (la.iter().zip(lb))
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    (d, a.tokens == b.tokens)
}

/// Of two first-token logit rows: KL(a ‖ b), the largest difference of a logit, and whether the top
/// token is the same.
fn distance(a: &Generated, b: &Generated) -> (f64, f32, bool) {
    let (la, lb) = (
        a.first_logits.as_ref().unwrap(),
        b.first_logits.as_ref().unwrap(),
    );
    let lsm = |l: &[f32]| {
        let m = l.iter().fold(f32::MIN, |m, &x| m.max(x)) as f64;
        let z = l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
        l.iter().map(|&x| x as f64 - z).collect::<Vec<f64>>()
    };
    let (pa, pb) = (lsm(la), lsm(lb));
    let kl = pa.iter().zip(&pb).map(|(x, y)| x.exp() * (x - y)).sum();
    let d = (la.iter().zip(lb)).fold(0f32, |d, (x, y)| d.max((x - y).abs()));
    let top = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j]));
    (kl, d, top(la) == top(lb))
}

/// llama.cpp's embedding rows of a reference image (`tools/vision/refs.sh`) and its grid.
fn oracle_rows(case: &str, img: &str) -> Option<(Grid, Vec<f32>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/vision");
    let mm = gguf::Model::open(gguf::locate::mmproj_path()).ok()?;
    let cfg = vision::Config::from_gguf(&mm).ok()?;
    let png = std::fs::read(root.join(format!("img/{img}.png"))).ok()?;
    let u = |o: usize| u32::from_be_bytes(png[o..o + 4].try_into().unwrap());
    let rgb = std::fs::read(root.join(format!("img/{img}.rgb"))).ok()?;
    let grid = vision::prep::preprocess(&cfg, &rgb, u(16), u(20), 8, 4096).grid;
    let rows = dump::read(root.join(case).join("embd.bin")).ok()?.f;
    assert_eq!(rows.len(), grid.tokens() as usize * 2048, "{case}: rows");
    Some((grid, rows))
}

/// `text[..at - 1]`, `<|vision_start|>`, the image's cells from `at` on, `<|vision_end|>`, `tail`.
fn with_image(text: &[u32], at: usize, cells: usize, tail: &[u32]) -> Vec<u32> {
    let mut p = text[..at - 1].to_vec();
    p.push(VISION_START);
    p.extend(vec![IMAGE_PAD; cells]);
    p.push(VISION_END);
    p.extend(tail);
    p
}

/// Finding 1 of the audit. Conversation A is parked; a request B that shares A's first 4,200 tokens
/// starts from A's checkpoint at 4,096 — and A, asked for again, must come back whole: before the fix
/// B took A off the shelf and released everything beyond its prefix, so the return to A decoded all
/// but 4,096 tokens again.
#[test]
#[ignore = "needs the GPU"]
fn parked_branch() {
    let r = Rig::new();
    let long = gguf::locate::prompt("long.txt");
    let pa = r.chat(&long.chars().take(45_000).collect::<String>());
    let pc = r.chat(&gguf::locate::prompt("reason.txt"));
    let tail: String = long.chars().skip(60_000).take(6_000).collect();
    let mut pb = pa[..4200].to_vec();
    pb.extend(r.tok.encode(&tail, false));
    pb.extend(r.ask("Ignore the text above. Name three prime numbers."));
    assert!(pa.len() > 8192 && pf_max() == 1024, "{} tokens", pa.len());
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &r.w.model, 1 << 30).unwrap();
    let mut dec = r.decoder(&g, &dw, false);
    let mut sess = Session::default();
    let a1 = r.go(&mut dec, &mut sess, &pa, &[], 8, 3);
    let c1 = r.go(&mut dec, &mut sess, &pc, &[], 8, 3);
    let b1 = r.go(&mut dec, &mut sess, &pb, &[], 8, 3);
    let held = (sess.parked_bytes() + sess.parked_host_bytes()) >> 20;
    let a2 = r.go(&mut dec, &mut sess, &pa, &[], 8, 3);
    let b2 = r.go(&mut dec, &mut sess, &pb, &[], 8, 3);
    sess.destroy(&mut dec);
    let fa = r.go(&mut dec, &mut Session::default(), &pa, &[], 8, 0);
    let fb = r.go(&mut dec, &mut Session::default(), &pb, &[], 8, 0);
    let n = pa.len() - 1;
    println!(
        "parked_branch: A {} prompt tokens (cold {:.2} s), parked by C: {}; branch B reused {} (unparked {}, swap {:.1} ms, \
         {held} MiB parked after it); return to A reused {} of {n}, {} to decode again, prompt {:.3} s (unparked {}, \
         swap {:.1} ms); B again reused {} of {}",
        pa.len(),
        a1.stats.prompt_s,
        c1.stats.parked,
        b1.stats.reused,
        b1.stats.unparked,
        1e3 * b1.stats.swap_s,
        a2.stats.reused,
        n - a2.stats.reused,
        a2.stats.prompt_s,
        a2.stats.unparked,
        1e3 * a2.stats.swap_s,
        b2.stats.reused,
        pb.len() - 1,
    );
    let (sa, sb, sb2) = (same(&a2, &fa), same(&b1, &fb), same(&b2, &fb));
    println!(
        "  against fresh runs: A logits differing {} tokens equal {}; B {} {}; B again {} {}",
        sa.0, sa.1, sb.0, sb.1, sb2.0, sb2.1
    );
    dec.destroy();
    dw.free(&g);
    assert!(c1.stats.parked && b1.stats.unparked);
    assert_eq!(b1.stats.reused, 4096);
    assert!(matches!(
        b1.stats.cache_events.last(),
        Some(engine::spec::CacheEvent::Restore {
            retained: true,
            branch: true,
            reused: 4096,
            ..
        })
    ));
    assert_eq!((sb, sb2), ((0, true), (0, true)), "the branch");
    assert_eq!(sa, (0, true), "the conversation that was parked");
    assert_eq!(a2.stats.reused, n, "the parked conversation lost its rest");
    assert_eq!(b2.stats.reused, pb.len() - 1, "the branch, parked in turn");
}

/// Finding 2 of the audit, first path. The prompt has an image over the chunk boundary at 2 · chunk
/// and a checkpoint before it; it is cancelled while the second chunk runs, so the decoder stands
/// inside the image. The retry must go on from there (before the fix the session was left empty and
/// the retry reused nothing, not even the checkpoint) and give what an undisturbed run gives.
#[test]
#[ignore = "needs the GPU"]
fn image_cancel() {
    let r = Rig::new();
    let Some((grid, rows)) = oracle_rows("wide1000-llm", "wide1000") else {
        return eprintln!("no oracle rows (tools/vision/refs.sh), skipped");
    };
    let (n, pf) = (grid.tokens() as usize, pf_max() as usize);
    assert!(n >= 16 && n / 2 < pf - 8, "{n} image cells");
    let text = r.tok.encode(&gguf::locate::prompt("long.txt"), false);
    let at = 2 * pf - n / 2;
    let mut tail = text[5000..5200].to_vec();
    tail.extend(r.ask("Describe the image."));
    let prompt = with_image(&text, at, n, &tail);
    let images = [ImageCells {
        at,
        grid,
        id: 1,
        rows: &rows,
        canvas: None,
    }];
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &r.w.model, 1 << 30).unwrap();
    let mut dec = r.decoder(&g, &dw, true);
    // twice: the first run also allocates the prefill scratch
    r.go(&mut dec, &mut Session::default(), &prompt, &images, 8, 0);
    let full = r.go(&mut dec, &mut Session::default(), &prompt, &images, 8, 0);
    let t = full.stats.prompt_s;
    let mut out = None;
    for share in [0.5, 0.6, 0.42, 0.55] {
        let mut sess = Session::default();
        let cut = r.go_cancelled(&mut dec, &mut sess, &prompt, &images, share * t);
        assert!(cut.cancelled && cut.tokens.is_empty());
        let held = dec.checkpoints();
        let retry = r.go(&mut dec, &mut sess, &prompt, &images, 8, 0);
        sess.destroy(&mut dec);
        let got = retry.stats.reused;
        println!(
            "image_cancel: {} cells, image at {at}..{}; cancelled after {:.0} of {:.0} ms, checkpoints held {held:?}; \
             the retry reused {got}",
            prompt.len(),
            at + n,
            1e3 * share * t,
            1e3 * t
        );
        // (a cancel that came between two text chunks is not the case under test: once more)
        if got == 0 || (at..at + n).contains(&got) {
            out = Some((retry, held));
            break;
        }
    }
    let (retry, held) = out.expect("no cancel landed inside the image");
    let s = same(&retry, &full);
    println!(
        "  against the undisturbed run: logits differing {}, tokens equal {}",
        s.0, s.1
    );
    dec.destroy();
    dw.free(&g);
    assert_eq!(held, [pf as u32], "the checkpoint before the image");
    assert_eq!(s, (0, true));
    assert_eq!(retry.stats.reused, 2 * pf, "the cancelled prefill was lost");
}

/// Finding 3 of the audit. A warm request starts at cell 64,003 (no multiple of 64) and its prompt
/// ends 55 cells before the context does, with an image in its last chunk: the chunk's padding to 64
/// would end beyond the context. Before the fix that chunk "did not fit", its cells were left to
/// windows and steps, and the image cell among them stopped the engine thread with an assertion. Now
/// the chunks are cut at a multiple of 64 and all fit. Then the case no cut can help: a start inside
/// the context's last 63 cells with an image after it is decoded from the prompt's beginning.
#[test]
#[ignore = "needs the GPU"]
fn image_near_limit() {
    let r = Rig::new();
    let Some((grid, rows)) = oracle_rows("small100", "small100") else {
        return eprintln!("no oracle rows (tools/vision/refs.sh), skipped");
    };
    let n = grid.tokens() as usize;
    assert!(n <= 24, "{n} image cells");
    let mut text = r.tok.encode(&gguf::locate::prompt("long80k.txt"), false);
    while text.len() < CTX as usize {
        text.extend_from_within(..);
    }
    let ctx = CTX as usize;
    // P1 ends at an odd cell: its end checkpoint is where P2 resumes
    let p1 = text[..ctx - 1532].to_vec();
    let at = ctx - 436;
    let mut p2 = with_image(&text, at, n, &[]);
    let fill = ctx - 55 - p2.len();
    p2.extend_from_slice(&text[at + n..at + n + fill]);
    assert_eq!((p1.len() - 1) % 64, 3);
    assert_eq!(p2[..p1.len()], p1[..]);
    let im2 = [ImageCells {
        at,
        grid,
        id: 1,
        rows: &rows,
        canvas: None,
    }];
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &r.w.model, 1 << 30).unwrap();
    let mut dec = r.decoder(&g, &dw, true);
    let mut sess = Session::default();
    let a = r.go(&mut dec, &mut sess, &p1, &[], 1, 0);
    println!(
        "image_near_limit: P1 {} tokens in {:.2} s; P2 {} cells, image at {at}..{}",
        p1.len(),
        a.stats.prompt_s,
        p2.len(),
        at + n
    );
    let b = r.go(&mut dec, &mut sess, &p2, &im2, 4, 0);
    sess.destroy(&mut dec);
    println!(
        "  warm P2: reused {} of {}, prompt {:.3} s",
        b.stats.reused,
        p2.len() - 1,
        b.stats.prompt_s
    );
    // a fresh run decodes the same cells in other chunks: the same tokens, logits close
    let mut fresh = Session::default();
    let f = r.go(&mut dec, &mut fresh, &p2, &im2, 4, 0);
    let (lb, lf) = (b.first_logits.unwrap(), f.first_logits.as_ref().unwrap());
    let kl = dump::kl_logits(&lb, lf);
    println!(
        "  against a fresh run ({:.2} s): tokens equal {}, first-token KL {kl:.2e}, top-1 {} / {}",
        f.stats.prompt_s,
        b.tokens == f.tokens,
        dump::argmax(&lb),
        dump::argmax(lf)
    );
    // P3 goes on from P2's end checkpoint, 55 cells before the context's end, with a second image
    let mut p3 = p2.clone();
    p3.push(if f.tokens[0] == text[7] {
        text[8]
    } else {
        text[7]
    });
    p3.extend_from_slice(&text[100..108]);
    let at3 = p3.len() + 1;
    let p3 = with_image(&[&p3[..], &[0]].concat(), at3, n, &text[200..212]);
    assert!(p3.len() + 4 <= ctx && (p2.len() - 1) > ctx - 64);
    let im3 = [
        im2[0],
        ImageCells {
            at: at3,
            grid,
            id: 2,
            rows: &rows,
            canvas: None,
        },
    ];
    let c = r.go(&mut dec, &mut fresh, &p3, &im3, 4, 0);
    fresh.destroy(&mut dec);
    println!(
        "  P3 {} cells from a start at {}: reused {}, prompt {:.2} s, {} tokens",
        p3.len(),
        p2.len() - 1,
        c.stats.reused,
        c.stats.prompt_s,
        c.tokens.len()
    );
    dec.destroy();
    dw.free(&g);
    // from P1's end checkpoint, or one cell later when P1's produced token is P2's next one
    assert!(
        [p1.len() - 1, p1.len()].contains(&b.stats.reused) && !b.stats.reused.is_multiple_of(64),
        "warm start at {}",
        b.stats.reused
    );
    assert!(b.tokens == f.tokens && kl < 0.05, "warm against fresh");
    assert_eq!(c.stats.reused, 0, "no chunk fits from there");
    assert!(!c.tokens.is_empty());
}

// The tests below use what the fixes added and have no counterpart on the engine before them.

/// Finding 4 of the audit. With one shelf place, A is parked and D is live; the request that leaves D
/// would park it in A's place. Host memory refuses the park (`set_park_keep`): A must still be there
/// and come back whole (before the fix A was released first and both were gone).
#[test]
#[ignore = "needs the GPU"]
fn park_refused() {
    let r = Rig::new();
    let long = gguf::locate::prompt("long.txt");
    let pa = r.chat(&long.chars().take(9_000).collect::<String>());
    let pd = r.chat(&long.chars().skip(20_000).take(9_000).collect::<String>());
    let pc = r.chat(&gguf::locate::prompt("reason.txt"));
    assert!(pa.len() > 2048 && pd.len() > 2048);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &r.w.model, 1 << 30).unwrap();
    let mut dec = r.decoder(&g, &dw, false);
    let mut sess = Session::default();
    r.go(&mut dec, &mut sess, &pa, &[], 8, 1);
    let d1 = r.go(&mut dec, &mut sess, &pd, &[], 8, 1);
    assert!(d1.stats.parked && sess.parked() == 1, "A parked");
    // Neither an impossible payload nor host pressure after planning may cost
    // A a single checkpoint. A cold refusal must leave D's slots intact too.
    let before = (sess.parked_bytes(), dec.checkpoints());
    sess.set_park_budget(1);
    assert_eq!(
        sess.park_live(&mut dec, 1).unwrap(),
        engine::spec::ParkOutcome::Refused
    );
    assert_eq!((sess.parked_bytes(), dec.checkpoints()), before);
    sess.set_park_budget(before.0 + (64 << 20));
    dec.set_park_keep(u64::MAX);
    assert_eq!(
        sess.park_live(&mut dec, 2).unwrap(),
        engine::spec::ParkOutcome::Refused
    );
    assert_eq!((sess.parked_bytes(), dec.checkpoints()), before);
    let c1 = r.go(&mut dec, &mut sess, &pc, &[], 8, 1);
    let left = sess.parked();
    assert!(c1.stats.park_refused);
    assert!(
        matches!(c1.stats.cache_events.as_slice(), [engine::spec::CacheEvent::Park(p)]
        if p.reason == "host_budget" && !p.changed_existing && p.before_bytes == before.0
            && p.requested_bytes > 0)
    );
    assert_eq!((c1.stats.evicted, c1.stats.thinned), (0, 0));
    assert_eq!(sess.parked_bytes(), before.0);
    sess.set_park_budget(Config::PARK_BUDGET);
    dec.set_park_keep(4 << 30);
    let a2 = r.go(&mut dec, &mut sess, &pa, &[], 8, 1);
    sess.destroy(&mut dec);
    let fa = r.go(&mut dec, &mut Session::default(), &pa, &[], 8, 0);
    let s = same(&a2, &fa);
    println!(
        "park_refused: the refused park of D: parked {}, sequences left on the shelf {left}; return to A reused {} of {} \
         (unparked {}); against a fresh run: logits differing {}, tokens equal {}",
        c1.stats.parked,
        a2.stats.reused,
        pa.len() - 1,
        a2.stats.unparked,
        s.0,
        s.1
    );
    dec.destroy();
    dw.free(&g);
    assert!(!c1.stats.parked && left == 1, "A was released for nothing");
    assert!(a2.stats.unparked && a2.stats.reused == pa.len() - 1);
    assert_eq!(s, (0, true));
}

/// Finding 2 of the audit, second path. A speculative prompt is cancelled between two chunks: the
/// hidden row its next chunk starts from lies in the prefill scratch. The vision tower then encodes
/// an image in that scratch (an image the cache does not hold). Before the fix the session was given
/// up for that; now the row is moved out first, and the retry goes on and gives what an undisturbed
/// run gives — for a text prompt and for one cancelled inside an image.
#[test]
#[ignore = "needs the GPU"]
fn scratch_handoff() {
    use engine::vit::{Home, Vit};
    let r = Rig::new();
    let (Ok(mm), Some((grid, rows))) = (
        gguf::Model::open(gguf::locate::mmproj_path()),
        oracle_rows("wide1000-llm", "wide1000"),
    ) else {
        return eprintln!("mmproj or oracle rows absent, skipped");
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/vision/img");
    let png = std::fs::read(root.join("small100.png")).unwrap();
    let u = |o: usize| u32::from_be_bytes(png[o..o + 4].try_into().unwrap());
    let rgb = std::fs::read(root.join("small100.rgb")).unwrap();
    let vcfg = vision::Config::from_gguf(&mm).unwrap();
    let px = vision::prep::preprocess(&vcfg, &rgb, u(16), u(20), 8, 1024);
    let (n, pf) = (grid.tokens() as usize, pf_max() as usize);
    let text = r.tok.encode(&gguf::locate::prompt("long.txt"), false);
    let mut p_text = text[..2 * pf + 500].to_vec();
    p_text.extend(r.ask("Summarise the text."));
    let at = 2 * pf - n / 2;
    let mut tail = text[5000..5200].to_vec();
    tail.extend(r.ask("Describe the image."));
    let p_image = with_image(&text, at, n, &tail);
    let images = [ImageCells {
        at,
        grid,
        id: 1,
        rows: &rows,
        canvas: None,
    }];
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &r.w.model, 1 << 30).unwrap();
    let mut dec = r.decoder(&g, &dw, true);
    dec.prefill_alloc().unwrap();
    let mut vit = Vit::with_scratch(&g, &mm, 1024, Home::Stream, false).unwrap();
    let have = dec.prefill_scratch().unwrap().size;
    assert!(
        have >= vit.scratch_bytes(),
        "prefill scratch of {have} bytes"
    );
    // as the server: a checkpoint every second chunk, so the chunk before it leaves its row in the scratch
    r.every.store(2 * pf, Ordering::Relaxed);
    let mut bad = 0;
    let cases = [
        ("text", &p_text, &[][..], [0.25, 0.3, 0.2, 0.35]),
        ("image", &p_image, &images[..], [0.6, 0.65, 0.55, 0.7]),
    ];
    for (name, prompt, images, shares) in cases {
        r.go(&mut dec, &mut Session::default(), prompt, images, 8, 0);
        let full = r.go(&mut dec, &mut Session::default(), prompt, images, 8, 0);
        let t = full.stats.prompt_s;
        let mut done = false;
        for share in shares {
            let mut sess = Session::default();
            let cut = r.go_cancelled(&mut dec, &mut sess, prompt, images, share * t);
            assert!(cut.cancelled);
            let live = dec.chunk_row_live();
            dec.chunk_row_keep().unwrap();
            assert!(!dec.chunk_row_live());
            let (enc, _) = vit
                .encode_in(&g, &px, false, dec.prefill_scratch().unwrap())
                .unwrap();
            let retry = r.go(&mut dec, &mut sess, prompt, images, 8, 0);
            sess.destroy(&mut dec);
            let s = same(&retry, &full);
            println!(
                "scratch_handoff {name}: cancelled after {:.0} of {:.0} ms, hidden row in the scratch: {live}; the tower \
                 encoded {} cells there; the retry reused {} of {}; against the undisturbed run: logits differing {}, \
                 tokens equal {}",
                1e3 * share * t,
                1e3 * t,
                enc.len() / 2048,
                retry.stats.reused,
                prompt.len() - 1,
                s.0,
                s.1
            );
            // (a cancel before the first chunk's end leaves nothing to hand over: once more)
            if live && retry.stats.reused >= pf {
                bad += (s != (0, true)) as usize;
                done = true;
                break;
            }
        }
        assert!(done, "{name}: no cancel landed between two chunks");
    }
    vit.destroy(&g);
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// TODO TT1 (DC9's header checkpoint). A prompt in the shape Qwen Code sends — the template's system
/// block with the tool list, the client's system message, the first user turn — and a second
/// conversation on the same system part: it must start at that part's end (both header checkpoints
/// kept, the second one exact) and give what a run from an empty decoder with the same chunk ends
/// gives. A prompt of one user message has its second message start 13 tokens in: no chunk ends
/// there and no checkpoint is kept for it. The marks are found as the server finds them
/// (`server::engine_worker::marks`).
#[test]
#[ignore = "needs the GPU"]
fn header_points() {
    let r = Rig::new();
    let long = gguf::locate::prompt("long.txt");
    let cut = |a: usize, n: usize| long.chars().skip(a).take(n).collect::<String>();
    let turn = r.tok.encode("<|im_start|>", true)[0];
    let system = r.tok.encode("system", false)[0];
    let marks = |p: &[u32]| -> Vec<usize> {
        let s: Vec<usize> = (0..p.len()).filter(|&i| p[i] == turn).collect();
        let other = s.iter().copied().find(|&i| p.get(i + 1) != Some(&system));
        s.get(1).copied().into_iter().chain(other).collect()
    };
    let head = r.tok.encode(
        &format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>system\n{}<|im_end|>\n",
            cut(0, 9_000),
            cut(9_000, 6_000)
        ),
        true,
    );
    let conv = |user: &str| {
        let mut p = head.clone();
        p.extend(r.tok.encode(&format!("<|im_start|>user\n{user}"), true));
        p.extend(r.ask("Name the three functions above that matter most."));
        p
    };
    let pf = pf_max() as usize;
    let p1 = conv(&cut(15_000, 12_000));
    let m = marks(&p1);
    let (h1, h2) = (m[0], m[1]);
    assert!(h1 >= 1024 && h2 >= h1 + 1024, "header at {h1} / {h2}");
    // the second conversation: its last chunk is a chunk in both runs it is compared in (a rest
    // below 40 tokens would go through windows, which round differently)
    let p2 = (0..20)
        .map(|i| conv(&cut(40_000, 10_000 - 300 * i)))
        .find(|p| (p.len() - 1) % pf >= 64 && (p.len() - 1 - h2) % pf >= 64)
        .expect("no length whose last chunk is a chunk in both runs");
    assert_eq!(marks(&p2), m);
    let p3 = r.chat(&cut(50_000, 4_000));
    let m3 = marks(&p3);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &r.w.model, 1 << 30).unwrap();
    let mut dec = r.decoder(&g, &dw, false);
    let mut sess = Session::default();
    sess.set_headers(&m);
    let a1 = r.go(&mut dec, &mut sess, &p1, &[], 8, 3);
    let held1 = dec.checkpoints();
    let b1 = r.go(&mut dec, &mut sess, &p2, &[], 8, 3);
    sess.set_headers(&m3);
    let c1 = r.go(&mut dec, &mut sess, &p3, &[], 8, 3);
    let held3 = dec.checkpoints();
    sess.destroy(&mut dec);
    let mut fresh = Session::default();
    fresh.set_headers(&m);
    let fb = r.go(&mut dec, &mut fresh, &p2, &[], 8, 0);
    let fb_grid = r.go(&mut dec, &mut Session::default(), &p2, &[], 8, 0);
    let fc = r.go(&mut dec, &mut Session::default(), &p3, &[], 8, 0);
    let (sb, sg, sc) = (same(&b1, &fb), same(&b1, &fb_grid), same(&c1, &fc));
    // chunk ends at the header against chunk ends on the grid: another realisation of the single-f16
    // prompt pass (the pair attention sums a query's cells in the order of its pair's union)
    let (kl, dmax, top) = distance(&b1, &fb_grid);
    let agree = (b1.tokens.iter().zip(&fb_grid.tokens))
        .take_while(|(x, y)| x == y)
        .count();
    println!(
        "header_points: system part ends at {h1} / {h2}; first conversation {} tokens cold {:.2} s, checkpoints {held1:?}; \
         second {} tokens shares {} and reused {} ({:?}, prompt {:.3} s; from an empty decoder {:.3} s); \
         against a fresh run with the same chunk ends: logits differing {} tokens equal {}; with chunk ends on the \
         grid alone: {} {} — first-token KL {kl:.3e}, largest logit difference {dmax:.4}, top token equal {top}, \
         {agree} of {} tokens equal",
        p1.len(),
        a1.stats.prompt_s,
        p2.len(),
        b1.stats.prefix,
        b1.stats.reused,
        b1.stats.resume,
        b1.stats.prompt_s,
        fb.stats.prompt_s,
        sb.0,
        sb.1,
        sg.0,
        sg.1,
        b1.tokens.len()
    );
    println!(
        "  one user message: {} tokens, message starts at {m3:?}, checkpoints {held3:?}, prompt {:.3} s; \
         against a fresh run: logits differing {} tokens equal {}",
        p3.len(),
        c1.stats.prompt_s,
        sc.0,
        sc.1
    );
    dec.destroy();
    dw.free(&g);
    assert!(held1.contains(&(h1 as u32)) && held1.contains(&(h2 as u32)));
    assert_eq!(b1.stats.reused, h2, "the second conversation's start");
    assert!(b1.stats.prefix >= h2 && b1.stats.prefix - h2 < 16);
    assert_eq!(sb, (0, true), "the second conversation");
    assert!(m3[0] < 64 && !held3.iter().any(|&c| (c as usize) < 64));
    assert_eq!(sc, (0, true), "the prompt without a header");
}

/// TODO MA5. Two agents on one engine: A and B take turns, each prompt 4K tokens more of its text and
/// a question.
/// Every turn must start within two chunks of where that conversation's last prompt left its text, and
/// the last turn of each must give a fresh run's tokens (the logits' bits are printed: chunk ends are
/// the same in both).
#[test]
#[ignore = "needs the GPU"]
fn two_agents_alternate() {
    let r = Rig::new();
    let long: Vec<char> = gguf::locate::prompt("long128k.txt").chars().collect();
    let text = |from: usize| long[from..from + 225_000].iter().collect::<String>();
    let full = [r.chat(&text(0)), r.chat(&text(224_000))];
    let lens: Vec<usize> = (2..=12).map(|t| 4096 * t).collect();
    assert!(
        full.iter().all(|f| f.len() > 49_152 + 512),
        "{:?}",
        full.map(|f| f.len())
    );
    // A turn's prompt: the conversation's text so far and a question. The next one leaves it where
    // the question starts, at a multiple of the chunk length: every chunk of every turn ends where a
    // fresh run's chunks end, so the fresh run is the bit-exact reference.
    let ask = r.ask("Which function above is called most often? One word.");
    let prompt = |f: &[u32], len: usize| [&f[..len], &ask[..]].concat();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &r.w.model, 1 << 30).unwrap();
    let mut dec = r.decoder(&g, &dw, false);
    let mut sess = Session::default();
    let mut rows = Vec::new();
    let mut last = Vec::new();
    for (t, &len) in lens.iter().enumerate() {
        for (q, f) in full.iter().enumerate() {
            let out = r.go(&mut dec, &mut sess, &prompt(f, len), &[], 8, 3);
            let s = &out.stats;
            // the checkpoint where the last prompt's text ended may have made room: one before it
            let want = if t == 0 { 0 } else { lens[t - 1] - 2048 };
            println!(
                "two_agents_alternate: {} turn {t:>2} prompt {len:>5} reused {:>5} (want >= {want:>5}) {:<10} parked {:<5} unparked {:<5} \
                 refused {:<5} evicted {} thinned {:>2} swap {:>5.1} ms, shelf {} MiB",
                ["A", "B"][q],
                s.reused,
                s.resume.as_str(),
                s.parked,
                s.unparked,
                s.park_refused,
                s.evicted,
                s.thinned,
                1e3 * s.swap_s,
                sess.parked_bytes() >> 20
            );
            rows.push((s.reused >= want, s.park_refused, s.evicted));
            if t + 1 == lens.len() {
                last.push(out);
            }
        }
    }
    sess.destroy(&mut dec);
    let len = *lens.last().unwrap();
    let fresh: Vec<Generated> = (full.iter())
        .map(|f| {
            r.go(
                &mut dec,
                &mut Session::default(),
                &prompt(f, len),
                &[],
                8,
                0,
            )
        })
        .collect();
    let eq: Vec<((usize, bool), f64)> = (last.iter().zip(&fresh))
        .map(|(a, b)| (same(a, b), distance(a, b).0))
        .collect();
    println!(
        "two_agents_alternate: the last turns against fresh runs ((logits differing, tokens equal), first-token KL): {eq:?}"
    );
    dec.destroy();
    dw.free(&g);
    assert!(
        rows.iter().all(|r| r.0),
        "a turn started below its conversation's last prompt"
    );
    assert!(
        rows.iter().all(|r| !r.1 && r.2 == 0),
        "a park was refused or a conversation released"
    );
    assert!(eq.iter().all(|e| e.0.1 && e.1 < 1e-3), "{eq:?}");
}

/// One request of a scripted conversation (`two_resident`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    /// The history so far, the last answer and a new turn.
    Append,
    /// The last prompt again.
    Retry,
    /// The last turn replaced by another: back to the prompt before it.
    Edit,
    /// An append whose generation the client ends after 3 tokens.
    Stop,
    /// An append the client gives up before anything of it is decoded.
    Cancel,
}

/// A conversation as the client holds it: the prompts sent and what came back.
struct Talk {
    /// Its text, in pieces of about 900 tokens: turn `k` asks about piece `k`. (Below 1,024: a
    /// replaced turn then costs its sequence less than a park is worth, so the edit stays in it.)
    pieces: Vec<String>,
    next: usize,
    prompts: Vec<Vec<u32>>,
    outs: Vec<Vec<u32>>,
    /// Its first prompt starts with these tokens (another conversation's first prompt) instead of
    /// the template's: it branches off that conversation.
    stem: Option<Vec<u32>>,
}

impl Talk {
    fn new(text: &[char], from: usize) -> Talk {
        let pieces = (0..40)
            .map(|k| {
                text[from + 2800 * k..from + 2800 * (k + 1)]
                    .iter()
                    .collect()
            })
            .collect();
        Talk {
            pieces,
            next: 0,
            prompts: Vec::new(),
            outs: Vec::new(),
            stem: None,
        }
    }

    /// The op that can be done now in place of `op` (a conversation starts with an append).
    fn can(&self, op: Op) -> Op {
        match (op, self.prompts.len()) {
            (_, 0) => Op::Append,
            // long enough: it stays below the 65536 cells of the smallest sequence
            (_, n) if self.prompts[n - 1].len() > 44_000 => Op::Retry,
            (Op::Edit, 1) => Op::Retry,
            // The branch is not edited: its second prompt end lies within 1,024 tokens of the
            // stem's, where the conversation it branched off is as good a start as its own parked
            // sequence (`SWAP_MIN`) and it would start earlier than alone.
            (Op::Edit, _) if self.stem.is_some() => Op::Retry,
            (op, _) => op,
        }
    }

    /// The prompt of `op`.
    fn prompt(&mut self, r: &Rig, op: Op) -> Vec<u32> {
        let n = self.prompts.len();
        let turn = |talk: &mut Talk, base: usize| {
            let piece = &talk.pieces[talk.next % talk.pieces.len()];
            talk.next += 1;
            let mut p = match (base, &talk.stem) {
                // a first prompt of two pieces: its end lies beyond the 1,024 tokens from which a
                // start is worth copying
                (0, None) => {
                    talk.next += 1;
                    return r.chat(&[piece.as_str(), talk.pieces[1].as_str()].concat());
                }
                (0, Some(stem)) => stem.clone(),
                _ => talk.prompts[base - 1].clone(),
            };
            if base > 0 {
                p.extend(&talk.outs[base - 1]);
                p.extend(r.ask(piece));
            } else {
                // the branch's first turn: two pieces, so that it ends more than 1,024 tokens
                // behind the stem and its own sequence is the better start from then on
                talk.next += 1;
                p.extend(r.ask(&[piece.as_str(), talk.pieces[1].as_str()].concat()));
            }
            p
        };
        match op {
            Op::Retry => self.prompts[n - 1].clone(),
            Op::Edit => turn(self, n - 1),
            Op::Append | Op::Stop | Op::Cancel => turn(self, n),
        }
    }

    /// Books the answer `out` to `prompt`.
    fn done(&mut self, op: Op, prompt: Vec<u32>, out: &Generated) {
        match op {
            Op::Cancel => return,
            Op::Retry | Op::Edit => {
                self.prompts.pop();
                self.outs.pop();
            }
            Op::Append | Op::Stop => {}
        }
        self.prompts.push(prompt);
        self.outs.push(out.tokens.clone());
    }
}

/// TODO MA2. A decoder with two resident sequences. (1) A and B take turns over 20 requests, each an
/// append: no request parks, unparks or copies anything, and from the second turn on each starts at
/// the end of its conversation. (2) A seeded order (`MA2_SEED`) of appends, retries, edits, early
/// stops and cancels over A, B and a third conversation C, which starts as a branch of A's first
/// prompt (its start is copied from A's sequence) and must park one of them. Every request
/// of both scripts must give the first-token logits (bit for bit) and the tokens of the same requests
/// of its conversation alone, on the decoder's one sequence; the same number of prompt tokens must
/// be reused. `MA2_CTX` (131072): the context whose card memory the two share
/// (`engine::decode::seq_room`).
#[test]
#[ignore = "needs the GPU"]
fn two_resident() {
    let r = Rig::new();
    // a checkpoint every four chunks: below the 24 slots at these lengths, so none is given up and
    // a conversation's checkpoints do not depend on the sequences it lived in
    r.every.store(4 * pf_max() as usize, Ordering::Relaxed);
    let long: Vec<char> = gguf::locate::prompt("long250k.txt").chars().collect();
    let seed: u64 = std::env::var("MA2_SEED").map_or(1, |v| v.parse().unwrap());
    let total: u32 = std::env::var("MA2_CTX").map_or(131072, |v| v.parse().unwrap());
    let q8 = !std::env::var("KV_Q8").is_ok_and(|v| v == "0");
    let (ctx, hot) = engine::decode::seq_room(total, q8, 2);
    // the scripts: (conversation, op)
    let turns: Vec<(usize, Op)> = (0..20).map(|i| (i % 2, Op::Append)).collect();
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) % n
    };
    let mixed: Vec<(usize, Op)> = (0..44)
        .map(|i| {
            // three turns each first: C's branch must not find A's first prompt as all A has, and
            // A's own prompt ends lie far enough behind the stem that A's sequence, parked, stays
            // the better start than C's
            if i < 6 {
                return (i % 2, Op::Append);
            }
            // C comes in at the tenth request, right behind one of A's (B's sequence is then the
            // one that makes room, and C's start is copied from A's); later one request in five
            if i == 8 || i == 9 {
                return (2 * (i - 8), Op::Append);
            }
            let q = match rnd(5) {
                4 if i >= 10 => 2,
                v => (v % 2) as usize,
            };
            let op = match rnd(20) {
                0..=10 => Op::Append,
                11..=13 => Op::Retry,
                14..=16 => Op::Edit,
                17..=18 => Op::Stop,
                _ => Op::Cancel,
            };
            (q, op)
        })
        .collect();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &r.w.model, 1 << 30).unwrap();
    let c = &r.w.cfg;
    let (eps, base) = (c.rms_eps, c.rope_freq_base as f32);
    // `MA2_VISION=1`: the decoder of a server with image input (a table of positions per sequence)
    let vis = std::env::var("MA2_VISION").is_ok_and(|v| v == "1");
    let mut dec = Decoder::with_seqs(&g, &dw, ctx, eps, base, false, q8, hot, vis, 2).unwrap();
    let rep = dec.memory_report(&dw);
    for l in rep.lines() {
        println!("two_resident: {l}");
    }
    let class = |c: &str| -> u64 { (rep.rows.iter().filter(|r| r.0 == c).map(|r| r.2)).sum() };
    assert_eq!(class("K/V caches"), class("K/V caches (other seqs)"));
    assert_eq!(class("GDN states"), class("GDN states (other seqs)"));
    println!(
        "two_resident: 2 sequences of {ctx} cells, {hot} on the card each (of a context of {total}), seed {seed}"
    );
    // one request: the op on its conversation through `sess`
    let run = |dec: &mut Decoder, sess: &mut Session, talk: &mut Talk, op: Op| {
        let op = talk.can(op);
        let prompt = talk.prompt(&r, op);
        r.cancel.store(op == Op::Cancel, Ordering::Relaxed);
        let stop = (op == Op::Stop).then_some(3);
        let out = r.go_until(dec, sess, &prompt, &[], 8, 3, stop);
        r.cancel.store(false, Ordering::Relaxed);
        let np = prompt.len();
        if op == Op::Cancel {
            assert_eq!(out.stats.reused + out.stats.prompt_unread, np);
        } else {
            assert_eq!(out.stats.prompt_unread, 0);
        }
        talk.done(op, prompt, &out);
        (op, np, out)
    };
    let a_first = Talk::new(&long, 0).prompt(&r, Op::Append);
    let talks = || {
        let mut t = [0usize, 280_000, 560_000].map(|from| Talk::new(&long, from));
        t[2].stem = Some(a_first.clone());
        t
    };
    let mut failed = Vec::new();
    for (name, script) in [("turns", &turns), ("mixed", &mixed)] {
        // every conversation alone, on the decoder's one sequence
        let mut solo: Vec<Option<(Op, usize, Generated)>> = script.iter().map(|_| None).collect();
        let mut alone = talks();
        for (q, talk) in alone.iter_mut().enumerate() {
            let mut sess = Session::default();
            if talk.stem.is_some() && script.iter().any(|s| s.0 == q) {
                // what it branches off: A's first request
                r.go(&mut dec, &mut sess, &a_first, &[], 8, 3);
            }
            for (i, &(_, op)) in script.iter().enumerate().filter(|(_, s)| s.0 == q) {
                solo[i] = Some(run(&mut dec, &mut sess, talk, op));
            }
            sess.destroy(&mut dec);
        }
        // ... and together
        let mut sess = Session::for_decoder(&dec);
        let mut both = talks();
        let (mut parks, mut forks, mut switches) = (0, 0, 0);
        for (i, &(q, op)) in script.iter().enumerate() {
            let (op, np, out) = run(&mut dec, &mut sess, &mut both[q], op);
            let (sop, snp, sout) = solo[i].as_ref().unwrap();
            assert_eq!((op, np), (*sop, *snp), "the scripts differ");
            let (s, a) = (&out.stats, &sout.stats);
            let eq = match (&out.first_logits, &sout.first_logits) {
                (Some(_), Some(_)) => same(&out, sout),
                (None, None) => (0, out.tokens == sout.tokens),
                _ => (usize::MAX, false),
            };
            let kl = match (&out.first_logits, &sout.first_logits) {
                (Some(_), Some(_)) if eq.0 > 0 => distance(&out, sout).0,
                _ => 0.0,
            };
            parks += s.parked as usize;
            forks += s.forked as usize;
            switches += s.switched as usize;
            println!(
                "two_resident {name} {i:>2}: {} {:<6} prompt {np:>5} seq {} reused {:>5} (alone {:>5}) {:<10} switch {:>5.2} ms \
                 parked {:<5} unparked {:<5} fork {:<5} swap {:>5.1} ms, first token {:>6.1} ms (alone {:>6.1}), logits differing {} tokens equal {} KL {kl:.1e}",
                ["A", "B", "C"][q],
                format!("{op:?}"),
                s.seq,
                s.reused,
                a.reused,
                s.resume.as_str(),
                1e3 * s.switch_s,
                s.parked,
                s.unparked,
                s.forked,
                1e3 * s.swap_s,
                1e3 * s.first_s,
                1e3 * a.first_s,
                eq.0,
                eq.1
            );
            if eq != (0, true) || s.reused != a.reused {
                failed.push(format!("{name} {i}: not the conversation alone"));
            }
            if name == "turns" {
                if s.parked || s.unparked || s.forked || s.swap_s != 0.0 {
                    failed.push(format!("{name} {i}: a park or a copy"));
                }
                if i >= 2 && (s.resume.as_str() != "live" || !s.switched) {
                    failed.push(format!("{name} {i}: not an append after a switch"));
                }
            }
        }
        println!(
            "two_resident {name}: {} requests, {switches} switches, {parks} parks, {forks} forks, {} resident, {} parked",
            script.len(),
            sess.resident(),
            sess.parked()
        );
        if name == "mixed" && (parks == 0 || forks == 0) {
            failed.push("mixed: the third conversation parked nobody or copied no start".into());
        }
        sess.destroy(&mut dec);
    }
    dec.destroy();
    dw.free(&g);
    assert!(failed.is_empty(), "{failed:#?}");
}
