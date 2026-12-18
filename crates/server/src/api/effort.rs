//! Which thinking level a chat request asks for.

use super::ApiError;
use serde_json::Value;
use template::Effort;

/// The request's level, `None` when it names none. In order: `chat_template_kwargs.enable_thinking:
/// false` (llama-server's switch; Qwen Code sends it with its side queries) wins over an effort that a
/// client's configuration adds to every request, then the top-level `reasoning_effort`, then
/// `chat_template_kwargs.reasoning_effort` and `reasoning.effort`. All map "medium" to high.
pub(super) fn from_request(req: &Value) -> Result<Option<Effort>, ApiError> {
    if req.pointer("/chat_template_kwargs/enable_thinking") == Some(&Value::Bool(false)) {
        return Ok(Some(Effort::Off));
    }
    let level = match req.get("reasoning_effort") {
        Some(Value::String(s)) => Some(s.as_str()),
        Some(Value::Null) | None => req
            .pointer("/chat_template_kwargs/reasoning_effort")
            .or_else(|| req.pointer("/reasoning/effort"))
            .and_then(Value::as_str),
        Some(_) => return Err(ApiError::bad("\"reasoning_effort\" must be a string")),
    };
    match level {
        Some("medium") => Ok(Some(Effort::High)),
        Some(s) => Effort::parse(s).map(Some).map_err(ApiError::bad),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::from_request;
    use serde_json::{Value, json};
    use template::Effort;

    fn level(req: Value) -> Option<Effort> {
        match from_request(&req) {
            Ok(e) => e,
            Err(_) => panic!("refused: {req}"),
        }
    }

    fn is(req: Value, want: &str) {
        let want = Effort::parse(want).ok();
        assert!(level(req.clone()) == want, "{req}");
    }

    #[test]
    fn reads_every_form() {
        is(json!({"reasoning_effort": "low"}), "low");
        is(
            json!({"reasoning_effort": "medium", "reasoning": {"effort":"low"}}),
            "high",
        );
        is(json!({"reasoning": {"effort": "medium"}}), "high");
        is(
            json!({"chat_template_kwargs": {"reasoning_effort": "low"}}),
            "low",
        );
        is(
            json!({"chat_template_kwargs": {"reasoning_effort": "medium"}}),
            "high",
        );
        is(json!({"reasoning": {"effort": "xhigh"}}), "xhigh");
        assert!(level(json!({})).is_none());
    }

    #[test]
    fn thinking_off_wins() {
        let req =
            json!({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}});
        is(req, "off");
    }

    #[test]
    fn refuses_an_unknown_level() {
        assert!(from_request(&json!({"reasoning_effort": "unknown"})).is_err());
        assert!(from_request(&json!({"reasoning_effort": 3})).is_err());
    }
}
