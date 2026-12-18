//! Two-turn mode (TODO B7): a cold turn 1 whose answer ends by itself, then turn 2 = the same
//! conversation + that answer + a tool result (or a user follow-up) on the server's warm prefix.
//!
//! Per seed: a small `cache_prompt: false` request first (it drops the server's live sequence, so
//! turn 1 starts cold although seed n − 1 left the same prompt behind), turn 1 with `cache_prompt:
//! true` and `--n1` tokens of room, turn 2 with `cache_prompt: true` and `--n` tokens. Turn 1 must
//! report `cache_n` 0 (and `--expect-prompt-tokens`, if given); an answer cut at `--n1` (`finish_reason` "length") is recorded, not refused.

use crate::Workload;
use crate::acc::Acc;
use serde_json::{Value, json};

pub struct Opts {
    /// room for turn 1's answer
    pub n1: u32,
    /// room for turn 2's answer (`--n`)
    pub n: u32,
    /// content of the tool message after each tool call of turn 1
    pub tool_result: String,
    /// user message after an answer without tool calls
    pub followup: String,
}

pub type Post<'a> = &'a dyn Fn(&Value) -> Result<(Value, f64), String>;
pub type Body<'a> = &'a dyn Fn(&Workload, u32, u32, bool) -> Value;

/// Turn 2's request: turn 1's request + the answer as the server returned it + the follow-up.
pub fn second(b1: &Value, answer: &Value, o: &Opts) -> Value {
    let mut b2 = b1.clone();
    b2["max_tokens"] = json!(o.n);
    let msgs = b2["messages"].as_array_mut().unwrap();
    let mut m = json!({"role": "assistant", "content": answer["content"].clone()});
    if let Some(r) = answer["reasoning_content"].as_str() {
        m["reasoning_content"] = json!(r);
    }
    let calls = answer["tool_calls"].as_array().cloned().unwrap_or_default();
    if !calls.is_empty() {
        m["tool_calls"] = json!(calls);
    }
    msgs.push(m);
    if calls.is_empty() {
        msgs.push(json!({"role": "user", "content": o.followup}));
    }
    for c in &calls {
        msgs.push(json!({"role": "tool", "tool_call_id": c["id"], "content": o.tool_result}));
    }
    b2
}

/// Runs seeds 1 … `seeds` of workload `w`; returns turn 1's and turn 2's group.
pub fn run(
    w: &Workload,
    seeds: u32,
    o: &Opts,
    expect: Option<u64>,
    body: Body,
    post: Post,
    row: &mut dyn FnMut(Value),
) -> Result<[Acc; 2], String> {
    let clear = Workload {
        name: "clear".into(),
        path: Default::default(),
        body: Value::String("Say OK.".into()),
    };
    let mut acc = [Acc::new(&w.name, Some(1)), Acc::new(&w.name, Some(2))];
    for seed in 1..=seeds {
        post(&body(&clear, 1, seed, false)).map_err(|e| format!("clear: {e}"))?;
        let b1 = body(w, o.n1, seed, true);
        let (v1, wall) = post(&b1).map_err(|e| format!("turn 1: {e}"))?;
        row(acc[0].add(seed, &v1, wall));
        let t = &v1["timings"];
        if t["cache_n"].as_u64() != Some(0) || expect.is_some_and(|e| t["prompt_n"] != e) {
            return Err(format!(
                "turn 1 seed {seed}: expected {expect:?} uncached prompt tokens, got prompt_n={} cache_n={}",
                t["prompt_n"], t["cache_n"]
            ));
        }
        let answer = &v1["choices"][0]["message"];
        let b2 = second(&b1, answer, o);
        let (v2, wall) = post(&b2).map_err(|e| format!("turn 2: {e}"))?;
        let mut r = acc[1].add(seed, &v2, wall);
        r["turn1_finish_reason"] = v1["choices"][0]["finish_reason"].clone();
        r["turn1_tool_calls"] = json!(answer["tool_calls"].as_array().map_or(0, Vec::len));
        r["messages"] = json!(b2["messages"].as_array().map_or(0, Vec::len));
        row(r);
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> Opts {
        Opts {
            n1: 8192,
            n: 512,
            tool_result: "RESULT".into(),
            followup: "MORE".into(),
        }
    }

    #[test]
    fn tool_calls_get_one_tool_message_each() {
        let b1 = json!({"messages": [{"role": "user", "content": "q"}], "max_tokens": 8192});
        let answer = json!({"role": "assistant", "content": null, "reasoning_content": "think",
            "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                           {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}]});
        let b2 = second(&b1, &answer, &opts());
        let m = b2["messages"].as_array().unwrap();
        assert_eq!(b2["max_tokens"], 512);
        assert_eq!(m.len(), 4);
        assert_eq!(m[1]["reasoning_content"], "think");
        assert_eq!(m[1]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(
            m[2],
            json!({"role": "tool", "tool_call_id": "a", "content": "RESULT"})
        );
        assert_eq!(m[3]["tool_call_id"], "b");
    }

    #[test]
    fn plain_answer_gets_the_followup() {
        let b1 = json!({"messages": [{"role": "user", "content": "q"}]});
        let answer = json!({"role": "assistant", "content": "A"});
        let b2 = second(&b1, &answer, &opts());
        let m = b2["messages"].as_array().unwrap();
        assert_eq!(m[1], json!({"role": "assistant", "content": "A"}));
        assert_eq!(m[2], json!({"role": "user", "content": "MORE"}));
        assert_eq!(b1["messages"].as_array().unwrap().len(), 1);
    }
}
