use super::*;

pub(super) fn seed(
    choice: Option<&Value>,
    tools: Option<&Value>,
) -> Result<Option<String>, ApiError> {
    let name = match choice {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) if s == "none" || s == "auto" => return Ok(None),
        Some(Value::String(s)) if s == "required" => None,
        Some(c @ Value::Object(_)) if c.get("type").is_none_or(|t| t == "function") => Some(
            c.pointer("/function/name")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::bad("tool_choice requires a function name"))?,
        ),
        _ => return Err(ApiError::bad("invalid tool_choice")),
    };
    let names: Vec<_> = tools
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
        .filter(|n| !n.is_empty())
        .collect();
    if let Some(n) = name
        && !names.contains(&n)
    {
        return Err(ApiError::bad(format!(
            "tool_choice names \"{n}\", which is not in \"tools\""
        )));
    }
    let seed = match (name, names.as_slice()) {
        (_, []) => return Err(ApiError::bad("tool_choice requires at least one tool")),
        (Some(n), _) | (None, &[n]) => format!("\n<function={n}>\n"),
        _ => "\n<function=".to_string(),
    };
    Ok(Some(seed))
}
