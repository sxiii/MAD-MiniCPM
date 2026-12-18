//! DC9: where a request's system messages end, in prompt tokens — the token index [`prepare`]
//! gives the engine as [`Prepared::sys_end`], for a checkpoint at the one position rewrites and
//! compactions keep sharing (the system prompt is what never changes).
//!
//! The leading run of system messages is rendered on its own; when that render is a prefix of the
//! whole prompt, its end is exact, and the tokens both tokenizations agree on are the boundary
//! (the boundary token can merge with what follows it in the whole prompt). Anything else — no
//! system messages, a template that renders the system segment differently in a shorter
//! conversation — gives `None`, and the engine takes no system checkpoint for this request.

use super::*;
use template::Effort;

/// The token index at which the leading system messages of `msgs` end in the rendered `prompt`
/// (`ids` = its token IDs). `None`: nothing to protect.
pub(super) fn of(
    app: &App,
    msgs: &[Value],
    tools: Option<&Value>,
    effort: Option<Effort>,
    prompt: &str,
    ids: &[u32],
) -> Option<usize> {
    if ids.is_empty() {
        return None; // `/apply-template` renders only
    }
    let system = |m: &Value| {
        matches!(
            m.get("role").and_then(Value::as_str),
            Some("system") | Some("developer")
        )
    };
    let k = msgs.iter().take_while(|m| system(m)).count();
    if k == 0 || k == msgs.len() {
        return None;
    }
    let prefix = app
        .tpl
        .render(
            &template::normalize_messages(&Value::Array(msgs[..k].to_vec())),
            tools,
            effort,
            false,
        )
        .ok()?;
    if !prompt.starts_with(&prefix) {
        return None;
    }
    let pre = app.tok.encode(&prefix, true);
    let n = pre.iter().zip(ids).take_while(|(a, b)| a == b).count();
    (n > 0).then_some(n)
}
