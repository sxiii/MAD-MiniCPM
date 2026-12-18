use super::stream::Events;
use super::*;

#[test]
fn request_conversion() {
    let req = json!({
        "system": [{"type": "text", "text": "x-anthropic-billing-header: cch=abc"},
                   {"type": "text", "text": "be short"}],
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hm"},
                {"type": "tool_use", "id": "t1", "name": "ls", "input": {"path": "."}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "a"}]},
                {"type": "text", "text": "go on"}]},
        ],
        "tools": [{"name": "ls", "description": "list", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "any"},
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "output_config": {"effort": "medium"},
    });
    let c = to_chat(&req).unwrap();
    let m = c["messages"].as_array().unwrap();
    assert_eq!(m[0], json!({"role": "system", "content": "be short"}));
    assert_eq!(m[2]["reasoning_content"], "hm");
    assert_eq!(
        m[2]["tool_calls"][0]["function"]["arguments"],
        "{\"path\":\".\"}"
    );
    assert_eq!(
        m[3],
        json!({"role": "tool", "tool_call_id": "t1", "content": "a"})
    );
    assert_eq!(m[4], json!({"role": "user", "content": "go on"}));
    assert_eq!(c["tools"][0]["function"]["name"], "ls");
    assert_eq!(c["tool_choice"], "required");
    assert_eq!(c["thinking_budget_tokens"], 1024);
    assert_eq!(c["reasoning_effort"], "high");
}

#[test]
fn thinking_off_sends_no_effort() {
    let req = json!({"messages": [], "thinking": {"type": "disabled"}, "output_config": {"effort": "high"}});
    let c = to_chat(&req).unwrap();
    assert_eq!(c["chat_template_kwargs"]["enable_thinking"], false);
    assert!(c.get("reasoning_effort").is_none());
}

#[test]
fn stream_with_a_tool_call() {
    let mut ev = Events::new(7);
    let mut out = Vec::new();
    for data in [
        r#"{"id":"chatcmpl-1","choices":[{"delta":{"role":"assistant","content":null}}]}"#,
        r#"{"id":"chatcmpl-1","choices":[{"delta":{"content":"ok"}}]}"#,
        r#"{"id":"chatcmpl-1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"ls","arguments":""}}]}}]}"#,
        r#"{"id":"chatcmpl-1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}"#,
        r#"{"id":"chatcmpl-1","choices":[{"delta":{},"finish_reason":"tool_calls"}],"timings":{"prompt_n":3,"cache_n":4,"predicted_n":9}}"#,
        "[DONE]",
    ] {
        out.extend(ev.feed(data));
    }
    let types: Vec<&str> = out.iter().map(|v| str_of(v, "type")).collect();
    assert_eq!(
        types,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert_eq!(out[4]["content_block"]["name"], "ls");
    assert_eq!(out[7]["delta"]["stop_reason"], "tool_use");
    assert_eq!(out[7]["usage"]["cache_read_input_tokens"], 4);
}

#[test]
fn whole_answer() {
    let v = json!({"id": "chatcmpl-1", "choices": [{"finish_reason": "tool_calls", "message": {
        "content": null, "reasoning_content": "r",
        "tool_calls": [{"id": "c1", "function": {"name": "ls", "arguments": "{\"a\":1}"}}]}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}}});
    let m = from_chat(&v);
    assert_eq!(m["content"][1]["input"]["a"], 1);
    assert_eq!(m["stop_reason"], "tool_use");
    assert_eq!(m["usage"]["input_tokens"], 6);
}
