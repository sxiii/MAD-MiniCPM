//! The per-round log of the engine thread (TODO B6).

use engine::spec;
use std::path::Path;

/// The log file of [`Options::round_log`], appended to; `None` (reported, not fatal) if it cannot be
/// opened.
pub fn open(p: &Path) -> Option<std::io::BufWriter<std::fs::File>> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
        .map_err(|e| eprintln!("engine: round log {}: {e}", p.display()))
        .ok()
        .map(std::io::BufWriter::new)
}

/// The expert-heat profile of [`Options::expert_heat`], written at shutdown: every layer's 256
/// experts with their pick counts, most picked first, and the sampled windows behind them. The
/// profile is a picture of the routing over the whole run — what an expert cache or the choice of
/// `--host-expert-layers` would want to know. Errors are reported, not fatal.
pub fn write_heat(p: &Path, h: &engine::decode::Heat) {
    let layers: Vec<Vec<[u64; 2]>> = (0..h.counts.len())
        .map(|il| h.rank(il).into_iter().map(|(e, n)| [e as u64, n]).collect())
        .collect();
    let json = serde_json::json!({ "windows": h.windows, "layers": layers });
    match serde_json::to_vec(&json) {
        Ok(bytes) => {
            if let Err(e) = std::fs::write(p, bytes) {
                eprintln!("engine: expert heat {}: {e}", p.display());
            }
        }
        Err(e) => eprintln!("engine: expert heat: {e}"),
    }
}

/// One JSON line per round of `g`: request time (Unix seconds), prompt length, seed, then the
/// fields of [`spec::RoundLog`]. Write errors are reported once per request and otherwise ignored.
/// One spec round of the MiniCPM worker (item 3): the per-round facts its [`RoundOut`] carries —
/// the Qwen4-only fields (source, region, margins, alt1/rej1) have no MiniCPM counterpart.
pub struct MiniRound {
    /// The cell the round started at (the window's `pos0`).
    pub pos: u32,
    /// Drafts offered (the window verifies `cols - 1` of them).
    pub drafted: u32,
    /// Drafts the window confirmed; the rest of `taken` is the correcting/bonus column.
    pub accepted: u32,
    /// The confirmed prefix length (Qwen4's `match_k`).
    pub match_k: u32,
    pub draft_ms: f32,
    pub verify_ms: f32,
    pub round_ms: f32,
}

/// Appends one JSON line per MiniCPM round (item 3), in [`write_rounds`]'s shape minus the
/// Qwen4-only fields. `rounds` empty = nothing written (a plain run has no rounds).
pub fn write_minicpm_rounds(
    f: &mut impl std::io::Write,
    prompt_n: usize,
    seed: u32,
    rounds: &[MiniRound],
) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let r3 = |x: f32| (x as f64 * 1e3).round() / 1e3;
    let mut r = Ok(());
    for l in rounds {
        let line = serde_json::json!({
            "t": (t * 1e3).round() / 1e3, "prompt_n": prompt_n, "seed": seed,
            "pos": l.pos, "drafted": l.drafted, "verified": l.drafted,
            "accepted": l.accepted, "match_k": l.match_k,
            "draft_ms": r3(l.draft_ms), "verify_ms": r3(l.verify_ms),
            "round_ms": r3(l.round_ms),
        });
        r = r.and_then(|_| writeln!(f, "{line}"));
    }
    if let Err(e) = r.and_then(|_| f.flush()) {
        eprintln!("engine: round log: {e}");
    }
}

pub fn write_rounds(f: &mut impl std::io::Write, prompt: &[u32], seed: u32, g: &spec::Generated) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let r3 = |x: f32| (x as f64 * 1e3).round() / 1e3;
    let mut r = Ok(());
    for l in &g.stats.log {
        let line = serde_json::json!({
            "t": (t * 1e3).round() / 1e3, "prompt_n": prompt.len(), "seed": seed,
            "pos": l.pos, "source": l.source.as_str(),
            "drafted": l.drafted, "verified": l.verified, "accepted": l.accepted,
            "match_k": l.match_k, "region": l.region.map(|r| r.as_str()),
            "margins": l.margins.iter().map(|&m| (m as f64 * 1e4).round() / 1e4).collect::<Vec<_>>(),
            "short_miss": l.short_miss, "alt1": l.alt1, "rej1": l.rej1,
            "draft_ms": r3(l.draft_ms), "verify_ms": r3(l.verify_ms), "round_ms": r3(l.round_ms),
        });
        r = r.and_then(|_| writeln!(f, "{line}"));
    }
    if let Err(e) = r.and_then(|_| f.flush()) {
        eprintln!("engine: round log: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minicpm_round_lines_are_json_in_the_qwen4_shape() {
        let mut buf = Vec::new();
        write_minicpm_rounds(
            &mut buf,
            27,
            42,
            &[MiniRound {
                pos: 30,
                drafted: 3,
                accepted: 2,
                match_k: 2,
                draft_ms: 4.1234,
                verify_ms: 5.6789,
                round_ms: 11.0,
            }],
        );
        let s = String::from_utf8(buf).unwrap();
        let v: serde_json::Value = serde_json::from_str(s.trim()).unwrap();
        assert_eq!(v["prompt_n"], 27);
        assert_eq!(v["seed"], 42);
        assert_eq!(v["pos"], 30);
        assert_eq!(v["drafted"], 3);
        assert_eq!(v["verified"], 3);
        assert_eq!(v["accepted"], 2);
        assert_eq!(v["match_k"], 2);
        assert_eq!(v["round_ms"], 11.0);
        assert!(v["t"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn no_rounds_write_nothing() {
        let mut buf = Vec::new();
        write_minicpm_rounds(&mut buf, 5, 1, &[]);
        assert!(buf.is_empty());
    }
}
