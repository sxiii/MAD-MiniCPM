use super::*;

/// Feeds `text` in pieces of `step` bytes; returns (reasoning, content, stopped).
fn run(thinking: bool, stops: &[&str], text: &str, step: usize) -> (String, String, bool) {
    let mut t = TextStream::new(
        thinking,
        stops.iter().map(|s| s.to_string()).collect(),
        None,
    );
    let (mut r, mut c) = (String::new(), String::new());
    for piece in text.as_bytes().chunks(step) {
        let d = t.push(piece);
        r += &d.reasoning;
        c += &d.content;
        if t.stopped() {
            break;
        }
    }
    let d = t.finish();
    (r + &d.reasoning, c + &d.content, t.stopped())
}

#[test]
fn splits_at_any_piece_size() {
    let text =
        "\nLet me think — größer.\n\n  Two.  \n</think>\n\nAnswer: 日本語 ok </thin not a tag\n";
    for step in 1..=text.len() {
        let (r, c, s) = run(true, &[], text, step);
        assert_eq!(r, "Let me think — größer.\n\n  Two.", "step {step}");
        assert_eq!(c, "Answer: 日本語 ok </thin not a tag\n", "step {step}");
        assert!(!s);
    }
}

#[test]
fn stop_strings_cut_the_content_only() {
    let text = "the END is near</think>one two END three";
    for step in 1..=text.len() {
        let (r, c, s) = run(true, &["END", "zzz", ""], text, step);
        assert_eq!(
            (r.as_str(), c.as_str(), s),
            ("the END is near", "one two ", true)
        );
    }
    // the earliest match wins, a held-back tail is given out at the end
    assert_eq!(
        run(false, &["cd", "bc"], "abcd", 1),
        ("".into(), "a".into(), true)
    );
    assert_eq!(
        run(false, &["xyz"], "  a xy", 1),
        ("".into(), "a xy".into(), false)
    );
}

#[test]
fn no_thinking_and_unfinished_thinking() {
    assert_eq!(run(false, &[], "\n\nhi </think> x", 3).1, "hi </think> x");
    // the length limit inside the reasoning: all of it is reasoning, trailing whitespace dropped
    assert_eq!(
        run(true, &[], " a b </thi", 2),
        ("a b </thi".into(), "".into(), false)
    );
    assert_eq!(
        run(true, &[], " a b \n", 2),
        ("a b".into(), "".into(), false)
    );
}

fn tools() -> Option<ToolTypes> {
    ToolTypes::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"enum": ["a", "w"]},
            "lines": {"type": "array"}, "force": {"type": "boolean"}, "count": {"type": ["integer", "null"]}}}}},
        {"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}
    ]))
}

fn run_tools(thinking: bool, text: &str, step: usize) -> (String, String, Vec<ToolCall>) {
    let mut t = TextStream::new(thinking, vec![], tools());
    let mut all = Delta::default();
    let pieces: Vec<&[u8]> = text.as_bytes().chunks(step).collect();
    for (i, piece) in pieces.iter().enumerate() {
        let d = if i + 1 < pieces.len() {
            t.push(piece)
        } else {
            let mut d = t.push(piece);
            let f = t.finish();
            d.reasoning += &f.reasoning;
            d.content += &f.content;
            d.tool_calls.extend(f.tool_calls);
            d
        };
        all.reasoning += &d.reasoning;
        all.content += &d.content;
        all.tool_calls.extend(d.tool_calls);
    }
    assert_eq!(t.tool_calls(), all.tool_calls.len());
    (all.reasoning, all.content, all.tool_calls)
}

fn call(name: &str, args: serde_json::Value) -> ToolCall {
    ToolCall {
        name: name.into(),
        arguments: args.to_string(),
    }
}

#[test]
fn tool_calls() {
    // the template's rendering of two calls after reasoning and content
    let text = "I will write.\n</think>\n\nWriting now.\n\n<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/a.rs\n</parameter>\n<parameter=content>\nfn main() {\n    // 123 </parameter> stays\n}\n\n</parameter>\n<parameter=mode>\nw\n</parameter>\n<parameter=lines>\n[1, 2]\n</parameter>\n<parameter=force>\ntrue\n</parameter>\n<parameter=count>\n3\n</parameter>\n<parameter=extra>\nnot json\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=run>\n</function>\n</tool_call>";
    let want = vec![
        call(
            "write_file",
            serde_json::json!({"path": "src/a.rs", "content": "fn main() {\n    // 123 </parameter> stays\n}\n",
                "mode": "w", "lines": [1, 2], "force": true, "count": 3, "extra": "not json"}),
        ),
        call("run", serde_json::json!({})),
    ];
    for step in 1..=text.len() {
        let (r, c, calls) = run_tools(true, text, step);
        assert_eq!(
            (r.as_str(), c.as_str()),
            ("I will write.", "Writing now."),
            "step {step}"
        );
        assert_eq!(calls, want, "step {step}");
    }
    // a string parameter keeps text that looks like JSON; a call straight out of the reasoning
    let (r, c, calls) = run_tools(
        true,
        "check <tool_call>\n<function=write_file>\n<parameter=path>\n123\n</parameter>\n</function>\n</tool_call>\n",
        7,
    );
    assert_eq!((r.as_str(), c.as_str()), ("check", ""));
    assert_eq!(
        calls,
        [call("write_file", serde_json::json!({"path": "123"}))]
    );
    // Python's literals where the schema wants no string; a string parameter keeps them as text
    let text = "<tool_call>\n<function=write_file>\n<parameter=force>\nTrue\n</parameter>\n<parameter=count>\nNone\n</parameter>\n<parameter=extra>\nFalse\n</parameter>\n<parameter=path>\nTrue\n</parameter>\n<parameter=lines>\nTrue or not\n</parameter>\n</function>\n</tool_call>";
    let want = [call(
        "write_file",
        serde_json::json!({"force": true, "count": null, "extra": false, "path": "True", "lines": "True or not"}),
    )];
    for step in [1, 3, 7, text.len()] {
        assert_eq!(run_tools(false, text, step).2, want, "step {step}");
        assert_eq!(run_parts(text, step).2, want, "step {step}");
    }
}

#[test]
fn forced_call() {
    let mut t = TextStream::new(false, vec![], tools()).in_call("\n<function=run>\n");
    let mut d = t.push(b"</function>\n</tool_");
    assert!(d.is_empty());
    d = t.push(b"call>");
    assert_eq!(d.tool_calls, [call("run", serde_json::json!({}))]);
    assert!(t.finish().is_empty());
}

#[test]
fn broken_or_unwanted_tool_calls_stay_text() {
    // cut by the length limit
    let (_, c, calls) = run_tools(false, "go <tool_call>\n<function=run>\n<param", 3);
    assert_eq!(c, "go<tool_call>\n<function=run>\n<param");
    assert!(calls.is_empty());
    // not the format
    let (_, c, calls) = run_tools(false, "a <tool_call>{\"name\": \"run\"}</tool_call> b", 5);
    assert_eq!(c, "a<tool_call>{\"name\": \"run\"}</tool_call> b");
    assert!(calls.is_empty());
    // no tools in the request
    let text = "x <tool_call>\n<function=run>\n</function>\n</tool_call>";
    assert_eq!(run(false, &[], text, 4).1, text);
}

#[test]
fn invalid_utf8() {
    let mut t = TextStream::new(false, vec![], None);
    let mut c = t.push(b"a\xffb\xe6\x97").content;
    c += &t.push(b"\xa5!\xe6").content;
    c += &t.finish().content;
    assert_eq!(c, "a\u{fffd}b日!");
}

#[test]
fn continued_text_keeps_its_leading_whitespace() {
    for step in 1..=8 {
        // content behind "The answer is"
        let mut t = TextStream::new(false, vec![], None).continued();
        let mut c = String::new();
        for piece in " 42.\n".as_bytes().chunks(step) {
            c += &t.push(piece).content;
        }
        assert_eq!(c + &t.finish().content, " 42.\n", "step {step}");
        // reasoning behind "Let me": its end is trimmed as ever, the content starts fresh
        let mut t = TextStream::new(true, vec![], None).continued();
        let (mut r, mut c) = (String::new(), String::new());
        for piece in "\n\nsee. \n</think>\n\nDone.".as_bytes().chunks(step) {
            let d = t.push(piece);
            r += &d.reasoning;
            c += &d.content;
        }
        let d = t.finish();
        assert_eq!(
            (r + &d.reasoning, c + &d.content),
            ("\n\nsee.".into(), "Done.".into())
        );
    }
}

/// As [`run_tools`] with incremental calls: the pieces put together again.
fn run_parts(text: &str, step: usize) -> (String, String, Vec<ToolCall>) {
    let mut t = TextStream::new(false, vec![], tools()).incremental(true);
    let (mut r, mut c) = (String::new(), String::new());
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut take = |d: Delta| {
        assert!(d.tool_calls.is_empty());
        r += &d.reasoning;
        c += &d.content;
        for p in d.call_parts {
            match p {
                CallPart::Start(name) => calls.push(ToolCall {
                    name,
                    arguments: String::new(),
                }),
                CallPart::Args(a) => calls.last_mut().unwrap().arguments += &a,
            }
        }
    };
    for piece in text.as_bytes().chunks(step) {
        take(t.push(piece));
    }
    take(t.finish());
    assert_eq!(t.tool_calls(), calls.len());
    (r, c, calls)
}

#[test]
fn incremental_calls_add_up_to_the_whole_ones() {
    for text in [
        // the template's rendering; a value with the closing tag, an empty one, Unicode, quotes
        "Writing now.\n\n<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/a.rs\n</parameter>\n<parameter=content>\nfn main() {\n    // 123 </parameter> stays, \"q\" \\ tab\t größer 日本\n}\n\n</parameter>\n<parameter=mode>\nw\n</parameter>\n<parameter=lines>\n[1, 2]\n</parameter>\n<parameter=force>\ntrue\n</parameter>\n<parameter=count>\n3\n</parameter>\n<parameter=extra>\nnot json\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=run>\n</function>\n</tool_call>",
        "<tool_call>\n<function=write_file>\n<parameter=path>\n</parameter>\n<parameter=content>\n\n\n</parameter>\n</function>\n</tool_call> after",
        // without the function's end tag; values without newlines around them
        "<tool_call><function=write_file><parameter=path>123</parameter><parameter=count>7</parameter></tool_call>",
        "<tool_call>\n<function=write_file>\n<parameter=content>\n</parameter> x </function> y\n</parameter>\n</tool_call>",
        // not calls
        "a <tool_call>{\"name\": \"run\"}</tool_call> b",
        "a <tool_call>\n<function=>\n</function>\n</tool_call> b <tool_call>\n<function=run>\n</function>\n</tool_call>",
    ] {
        let whole = run_tools(false, text, text.len());
        let args = |calls: &[ToolCall]| -> Vec<(String, serde_json::Value)> {
            calls
                .iter()
                .map(|c| (c.name.clone(), serde_json::from_str(&c.arguments).unwrap()))
                .collect()
        };
        for step in 1..=text.len() {
            let (r, c, calls) = run_parts(text, step);
            assert_eq!((&r, &c), (&whole.0, &whole.1), "step {step} of {text:?}");
            assert_eq!(args(&calls), args(&whole.2), "step {step} of {text:?}");
        }
    }
}

#[test]
fn incremental_calls_show_what_has_arrived() {
    let mut t = TextStream::new(false, vec![], tools()).incremental(true);
    assert!(
        t.push(b"ok <tool_call>\n<function=write_")
            .call_parts
            .is_empty()
    );
    assert_eq!(
        t.push(b"file>\n").call_parts,
        [
            CallPart::Start("write_file".into()),
            CallPart::Args("{".into())
        ]
    );
    assert_eq!(t.tool_calls(), 1);
    assert_eq!(
        t.push(b"<parameter=content>\nline \"one\"\nline two\n</para")
            .call_parts,
        [CallPart::Args(
            "\"content\":\"line \\\"one\\\"\\nline two".into()
        )]
    );
    // a value that is not a string comes when it has ended
    assert_eq!(
        t.push(b"meter>\n<parameter=lines>\n[1,").call_parts,
        [CallPart::Args("\",\"lines\":".into())]
    );
    assert_eq!(
        t.push(b" 2]\n</parameter>\n</function>\n</tool_call>")
            .call_parts,
        [CallPart::Args("[1,2]}".into())]
    );
    assert!(t.finish().is_empty());

    // text between the elements that is not in the format is skipped
    let (_, c, calls) = run_parts(
        "<tool_call>\n<function=run>\nhm <b> <parameter=x>\n1\n</parameter>\n</function> junk</tool_call>",
        3,
    );
    assert_eq!(c, "");
    assert_eq!(calls, [call("run", serde_json::json!({"x": 1}))]);

    // a forced call: the name is in the prompt
    let mut t = TextStream::new(false, vec![], tools())
        .incremental(true)
        .in_call("\n<function=run>\n");
    assert_eq!(
        t.push(b"</function>\n</tool_").call_parts,
        [CallPart::Start("run".into()), CallPart::Args("{}".into())]
    );
    assert!(t.push(b"call>").is_empty() && t.finish().is_empty());
}

#[test]
fn incremental_calls_cut_short() {
    // before the name is complete: content, as without the switch
    let (_, c, calls) = run_parts("go <tool_call>\n<function=ru", 3);
    assert_eq!(c, "go<tool_call>\n<function=ru");
    assert!(calls.is_empty());
    // after it: the call stays, its arguments are no complete JSON
    for step in 1..40 {
        let (_, c, calls) = run_parts(
            "go <tool_call>\n<function=write_file>\n<parameter=content>\nfn main() {\n</par",
            step,
        );
        assert_eq!(c, "go", "step {step}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        assert_eq!(calls[0].arguments, "{\"content\":\"fn main() {");
    }
}
