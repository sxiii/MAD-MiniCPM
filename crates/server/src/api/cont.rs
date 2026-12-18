//! The part of the final assistant message that the answer continues (`continue_final_message`).

use super::*;

/// The part of the final assistant message that the answer continues.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Part {
    Reasoning,
    Content,
}

/// `continue_final_message` as llama-server reads it: `true`, "content" or "reasoning_content" —
/// and, without the field, any conversation that ends in an assistant message. Gives the part asked
/// for (`None`: the caller's choice) and the message's reasoning and content; `None` for an
/// ordinary request.
pub(super) fn continuation(
    req: &Value,
    msgs: &[Value],
) -> Result<Option<(Option<Part>, String, String)>, ApiError> {
    let last = msgs.last().unwrap();
    let role = |m: &Value| m.get("role").and_then(Value::as_str).map(str::to_string);
    let assistant = role(last).as_deref() == Some("assistant");
    let want = match req.get("continue_final_message") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => None,
        Some(Value::Bool(true)) => Some(None),
        Some(Value::String(s)) if s == "content" => Some(Some(Part::Content)),
        Some(Value::String(s)) if s == "reasoning_content" => Some(Some(Part::Reasoning)),
        Some(_) => {
            return Err(ApiError::bad(
                "\"continue_final_message\" must be a boolean, \"content\" or \"reasoning_content\"",
            ));
        }
    };
    let want = match want {
        Some(w) => {
            if req.get("add_generation_prompt").and_then(Value::as_bool) != Some(false) {
                return Err(ApiError::bad(
                    "cannot set both \"add_generation_prompt\" and \"continue_final_message\" to true",
                ));
            }
            if !assistant {
                return Err(ApiError::bad(
                    "\"continue_final_message\" needs an assistant message at the end of \"messages\"",
                ));
            }
            w
        }
        None if assistant => {
            if msgs.len() >= 2 && role(&msgs[msgs.len() - 2]).as_deref() == Some("assistant") {
                return Err(ApiError::bad(
                    "cannot have 2 or more assistant messages at the end of the list",
                ));
            }
            None
        }
        None => return Ok(None),
    };
    if last
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|c| !c.is_empty())
    {
        return Err(ApiError::bad(
            "cannot continue an assistant message that contains tool calls",
        ));
    }
    let text = |v: Option<&Value>| match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => String::new(),
    };
    let reasoning = text(last.get("reasoning_content").or(last.get("reasoning")));
    Ok(Some((want, reasoning, text(last.get("content")))))
}
