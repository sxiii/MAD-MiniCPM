//! The CONTEXT row of the control center (TODO U1): the context window's fill — the running
//! request's prompt plus the tokens it has written, of `--ctx`; idle, the last request's total.

use super::{DIM, Phase, RST, Snap, bar, comma, two};

/// The CONTEXT row: a live bar while a request runs, the last request's footprint when idle.
pub(super) fn row(snap: &Snap, w: usize) -> String {
    let ctx = snap.ctx.max(1) as f64;
    match snap.phase {
        Phase::Prefill | Phase::Decode => {
            let used = snap.req_prompt + snap.req_tokens;
            let frac = (used as f64 / ctx).clamp(0.0, 1.0);
            two(
                &format!(
                    "  {DIM}CONTEXT{RST} {} {:.0}%",
                    bar(frac, (w / 4).clamp(20, 80)),
                    frac * 100.0
                ),
                &format!("{} / {} tokens", comma(used), comma(snap.ctx)),
                w,
            )
        }
        _ => match &snap.last_request {
            Some(g) if snap.ctx > 0 => {
                let used = (g.prompt_n + g.predicted_n) as f64;
                format!(
                    "  {DIM}CONTEXT{RST} {} / {} tokens · last request{RST}",
                    comma(used as u64),
                    comma(snap.ctx)
                )
            }
            _ => format!("  {DIM}CONTEXT{RST} {} window", comma(snap.ctx)),
        },
    }
}
