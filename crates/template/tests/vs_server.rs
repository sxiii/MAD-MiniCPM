//! Rendered prompts must equal llama-server's `/apply-template` for the same request.
//! Needs a reference server on 127.0.0.1:8799 (CPU build-ref, `--jinja`); skipped otherwise.
use serde_json::{Value, json};
use template::{ChatTemplate, Effort};

fn server(body: &Value) -> Option<Result<String, String>> {
    let r = ureq::post("http://127.0.0.1:8799/apply-template")
        .config()
        .http_status_as_error(false)
        .build()
        .send_json(body)
        .ok()?;
    let mut r = r;
    let v: Value = r.body_mut().read_json().ok()?;
    Some(match v.get("prompt").and_then(|p| p.as_str()) {
        Some(p) => Ok(p.to_string()),
        None => Err(v.to_string()),
    })
}

fn cases() -> Vec<Value> {
    let tools = json!([
        {"type": "function", "function": {"name": "read_file", "description": "Read a file. Ünïcödé ok — “quotes”", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path <a&b>"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}
    ]);
    let tool_turns = json!([
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Read src/main.rs and src/lib.rs"},
        {"role": "assistant", "content": "", "reasoning_content": "I will read both files.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "src/main.rs", "lines": [1, 2]}}},
            {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "src/lib.rs"}}}
        ]},
        {"role": "tool", "tool_call_id": "c2", "content": "pub fn lib() {}"},
        {"role": "tool", "tool_call_id": "c1", "content": "fn main() {}\n"},
        {"role": "assistant", "content": "Both files are tiny.", "reasoning_content": "  done  "},
        {"role": "user", "content": [{"type": "text", "text": "Thanks! Part one. "}, {"type": "text", "text": "Part two."}]}
    ]);
    let mut v = vec![];
    for eff in [
        None,
        Some("off"),
        Some("none"),
        Some("low"),
        Some("high"),
        Some("xhigh"),
    ] {
        let mut b = json!({"messages": [{"role": "user", "content": "Hello there"}]});
        if let Some(e) = eff {
            b["reasoning_effort"] = json!(e);
        }
        v.push(b);
    }
    v.push(json!({"messages": [{"role": "developer", "content": "dev msg"}, {"role": "user", "content": "x"}]}));
    v.push(json!({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}], "reasoning_effort": "low"}));
    v.push(json!({"messages": tool_turns, "tools": tools}));
    v.push(json!({"messages": tool_turns, "tools": tools, "reasoning_effort": "off"}));
    v.push(json!({"messages": [{"role": "user", "content": "with tools only"}], "tools": tools, "reasoning_effort": "xhigh"}));
    v.push(json!({"messages": [{"role": "user", "content": "Ünicode 中文 😀 \"quotes\" \\ back\nslash\ttab"}]}));
    // tool-call arguments as a JSON string, null content
    v.push(json!({"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "run", "arguments": "{\"cmd\": \"ls -la\", \"n\": 3}"}}]}, {"role": "tool", "tool_call_id": "a", "content": "ok"}], "tools": tools}));
    v
}

fn effort(b: &Value) -> Option<Effort> {
    b.get("reasoning_effort")
        .and_then(|e| e.as_str())
        .map(|e| Effort::parse(e).unwrap())
}

#[test]
fn renders_equal_llama_server() {
    let src_path = gguf::locate::model_path();
    if !src_path.exists()
        || server(&json!({"messages": [{"role": "user", "content": "x"}]})).is_none()
    {
        return eprintln!("model or reference server absent, skipped");
    }
    let m = gguf::Model::open(&src_path).unwrap();
    let t = ChatTemplate::from_gguf(&m).unwrap();
    let mut fails = 0;
    for (i, b) in cases().iter().enumerate() {
        let want = server(b).unwrap();
        let tools = b.get("tools").map(template::normalize_tools);
        let got = t.render(
            &template::normalize_messages(&b["messages"]),
            tools.as_ref(),
            effort(b),
            true,
        );
        match (&got, &want) {
            (Ok(g), Ok(w)) if g == w => {}
            _ => {
                fails += 1;
                eprintln!("case {i} differs\n  ours: {got:?}\n  ref:  {want:?}");
            }
        }
    }
    eprintln!("{} cases, {fails} mismatches", cases().len());
    assert_eq!(fails, 0);
}

#[test]
fn rejects_unknown_effort() {
    assert!(Effort::parse("medium").is_err());
    assert_eq!(Effort::parse("none").unwrap(), Effort::Off);
}
