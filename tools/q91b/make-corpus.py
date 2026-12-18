#!/usr/bin/env python3
"""Corpora of TODO 9.1b: token files and the list of scored sets under refs/q91b/.

  text   the first 3,072 tokens of bench/workloads/long.txt (= the corpus of 9.1; its references exist in refs/q91*)
  code   Rust source: crates/engine/src/decode.rs at commit be1d63d, the first 4,096 tokens
  agent  a coding-agent conversation through the chat template: system prompt, four tools, reasoning, tool
         calls, tool results (files of this repository at be1d63d, a test log), answers. The assistant text was
         written for this corpus (not sampled from the model under test, which would bias its NLL).
  long   the first 19,456 tokens of long.txt; only the last 1,024 positions are scored (20K depth)

Every token file has one more token than positions are scored (the last one is only a target).
Sets (refs/q91b/sets.txt): name corpus first count mode; mode steps = the engine feeds 0..first by single
steps, prefill = by prefill chunks (as a prompt is served).
"""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "refs/q91b")
CLI = os.path.join(ROOT, "target/release/amd-engine")
# The corpora were first cut at be1d63d (2026-12-07, TODO 9.1b); that history is gone — the public
# repo starts at 9eec06a (2026-12-08). The closest fixed snapshot of the same day, so the rebuild is
# byte-identical to the 9.1b corpora unless decode.rs or the agent's files moved in between.
COMMIT = "9eec06a"


def show(path):
    return subprocess.run(["git", "-C", ROOT, "show", f"{COMMIT}:{path}"], capture_output=True, text=True, check=True).stdout


def tokenize(text):
    r = subprocess.run([CLI, "tokenize", "--special", "-"], input=text, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def render(req):
    r = subprocess.run([CLI, "render"], input=json.dumps(req), capture_output=True, text=True, check=True)
    prompt, _, tail = r.stdout.rpartition("\n---\n")
    return prompt, json.loads(tail[tail.index("["):])


def agent():
    tools = [
        ("read_file", "Read a file from the workspace. Returns the text with line numbers stripped.",
         {"path": {"type": "string", "description": "Path relative to the workspace root"},
          "offset": {"type": "integer", "description": "First line to return (1-based)"},
          "limit": {"type": "integer", "description": "Number of lines to return"}}, ["path"]),
        ("run_shell", "Run a shell command in the workspace and return its combined output.",
         {"command": {"type": "string"}, "timeout_s": {"type": "integer", "default": 120}}, ["command"]),
        ("edit_file", "Replace one exact occurrence of old_text by new_text in a file.",
         {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
         ["path", "old_text", "new_text"]),
        ("grep", "Search the workspace with a regular expression.",
         {"pattern": {"type": "string"}, "glob": {"type": "string"}, "ignore_case": {"type": "boolean"}}, ["pattern"]),
    ]
    tools = [{"type": "function", "function": {"name": n, "description": d,
              "parameters": {"type": "object", "properties": p, "required": r}}} for n, d, p, r in tools]
    worker = show("crates/server/src/worker.rs")
    text_rs = "\n".join(show("crates/server/src/text.rs").split("\n")[:120])
    log = """running 7 tests
test text::tests::invalid_utf8 ... ok
test text::tests::forced_call ... ok
test text::tests::broken_or_unwanted_tool_calls_stay_text ... ok
test text::tests::no_thinking_and_unfinished_thinking ... ok
test text::tests::stop_strings_cut_the_content_only ... ok
test text::tests::splits_at_any_piece_size ... ok
test text::tests::tool_calls ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
"""
    call = lambda i, name, args: {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}
    msgs = [
        {"role": "system", "content": "You are a coding agent working in a Rust workspace. Read before you edit, keep changes small, "
         "run the tests after every change, and report what you verified. Do not guess at file contents."},
        {"role": "user", "content": "The server crate has a `Sink` trait somewhere in crates/server. I want to know what a sink "
         "has to do when the generation fails, and whether anything stops a job that nobody is waiting for. Look at the code first."},
        {"role": "assistant", "reasoning_content": "The user asks about the Sink trait in crates/server. I should not answer from "
         "memory. The trait is probably defined next to the job type, so worker.rs is the first file to read. After that I can "
         "check how the text side uses it.", "content": "I'll start with the file that defines the job types.",
         "tool_calls": [call(1, "read_file", {"path": "crates/server/src/worker.rs"})]},
        {"role": "tool", "tool_call_id": "call_1", "content": worker},
        {"role": "assistant", "reasoning_content": "worker.rs has everything about the contract. `Sink::finish` takes "
         "`self: Box<Self>` and a `Result<GenStats, Failure>`, so a failing generation ends in exactly one call to finish with "
         "Err. `Failure` has two cases: Unavailable (the comment says 503) and Internal. For the second question, `Job` carries "
         "`cancel: Arc<AtomicBool>` with the comment that it is set when nobody waits for the answer any more, and `tokens` "
         "returns a bool where false ends the generation. So there are two ways to stop. I should say which side sets the flag: "
         "this file does not show it, so I must not claim it.",
         "content": "Here is what the trait requires, from `crates/server/src/worker.rs`:\n\n"
         "- **Failure:** a sink gets exactly one `finish(self: Box<Self>, result)` call. On a failed generation `result` is "
         "`Err(Failure)`, and `Failure` is either `Unavailable` (the engine cannot take the request now, mapped to a 503) or "
         "`Internal`. Because `finish` consumes the box, a sink cannot be used after it, so there is no state to clean up "
         "afterwards.\n"
         "- **A job nobody waits for:** two things can stop it. `Sink::tokens` returns a `bool`, and `false` ends the "
         "generation; and every `Job` carries `cancel: Arc<AtomicBool>`, documented as set when nobody waits for the answer.\n\n"
         "What this file does not show is who sets `cancel` and where the worker reads it. Do you want me to trace that?"},
        {"role": "user", "content": "Not now. Second thing: in text.rs, is a tool call streamed while it is written or only at the end? "
         "And run the unit tests of the crate so we know the state before I change anything."},
        {"role": "assistant", "reasoning_content": "Two tasks. For the first I need the top of text.rs, where the module "
         "documentation should describe the behaviour; 120 lines are enough to see the types. The tests are independent of "
         "that, so I can ask for both at once: `cargo test -p server --lib` runs only the unit tests.",
         "content": "", "tool_calls": [call(2, "read_file", {"path": "crates/server/src/text.rs", "limit": 120}),
                                       call(3, "run_shell", {"command": "cargo test --release -p server --lib 2>&1 | tail -12", "timeout_s": 300})]},
        {"role": "tool", "tool_call_id": "call_2", "content": text_rs},
        {"role": "tool", "tool_call_id": "call_3", "content": log},
        {"role": "assistant", "reasoning_content": "The module documentation answers it directly: a call is held back until "
         "its end tag and given out whole. The `Mode::Tool` variant and the comment on `hold` (\"or is a tool call so far\") "
         "agree with that. The arguments become a JSON object; string-typed parameters are taken as they stand, everything "
         "else is read as JSON. The tests: 7 passed, 0 failed, so the crate is green before any change.",
         "content": "**Tool calls are not streamed while they are written.** The module documentation of `text.rs` says a "
         "`<tool_call>` block is held back until its end tag and given out whole, with its arguments as one JSON object. The "
         "state machine matches: in `Mode::Tool` the text accumulates in `hold`, and a `ToolCall` only exists once the block "
         "is complete. For a long call, such as writing a file, a client sees nothing until the closing tag arrives.\n\n"
         "Typing of the arguments, since it matters if you change this: a parameter whose schema type is `string` (or an enum "
         "of strings) is taken as it stands; any other value is parsed as JSON and kept as a string if it is none.\n\n"
         "**Unit tests:** `cargo test --release -p server --lib` ran 7 tests, 7 passed, 0 failed. The crate is green before "
         "your change."},
        {"role": "user", "content": "Good. Sketch how incremental streaming of the arguments could work without breaking the typed values."},
    ]
    return {"messages": msgs, "tools": tools}


def main():
    os.makedirs(OUT, exist_ok=True)
    long_ids = tokenize(open(os.path.join(ROOT, "bench/workloads/long.txt"), encoding="utf-8").read())
    code_ids = tokenize(show("crates/engine/src/decode.rs"))
    req = agent()
    json.dump(req, open(os.path.join(OUT, "agent.json"), "w"), indent=1)
    prompt, agent_ids = render(req)
    open(os.path.join(OUT, "agent.txt"), "w").write(prompt)
    na = (len(agent_ids) - 1) // 64 * 64
    corpora = {"text": long_ids[:3073], "code": code_ids[:4097], "agent": agent_ids[:na + 1], "long": long_ids[:19457]}
    for name, ids in corpora.items():
        open(os.path.join(OUT, name + ".tok"), "w").write(",".join(map(str, ids)) + "\n")
        print(f"{name}: {len(ids) - 1} positions (+1 target)")
    ha = na // 2 // 64 * 64
    sets = [
        ("text-short", "text", 64, 512, "steps"),
        ("text-deep", "text", 2560, 512, "prefill"),
        ("code-steps", "code", 64, 1984, "steps"),
        ("code-deep", "code", 2048, 2048, "prefill"),
        ("agent-steps", "agent", 64, ha - 64, "steps"),
        ("agent-deep", "agent", ha, na - ha, "prefill"),
        ("long-20k", "long", 18432, 1024, "prefill"),
    ]
    with open(os.path.join(OUT, "sets.txt"), "w") as f:
        for s in sets:
            f.write(" ".join(map(str, s)) + "\n")
            print(*s)


if __name__ == "__main__":
    main()
