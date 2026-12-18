#!/usr/bin/env python3
"""A graded tool-calling set through the endpoint (TODO G1).

    tools/toolcalls.py --url http://127.0.0.1:18090 --out DIR/toolcalls.jsonl
        [--seeds 3] [--only NAME,…] [--max-tokens 4096]
    tools/toolcalls.py --self-test

Every case is one chat request in Qwen Code's shape: the system prompt, the ten tool schemas and the
reminder parts of the captured first turn (bench/workloads/qwen-toolcall.json, project path replaced
by /work/app), then the case's own user text and, for some, a history of calls and results
(tools/toolcalls_cases.py). Thinking
on, `reasoning_effort` high, as the client sends it.

Runs per case: greedy not streamed, greedy streamed (the client's form; the two must give the same
calls), and `--seeds` sampled runs streamed (the server's default sampling, seed 1 … n).

A reply is graded in two steps, and the report keeps them apart:
  form   — every call names a listed tool; its arguments are one JSON object; required keys are
           there, no key outside the schema, every value of the schema's type and enum. A miss here
           is the engine's business (template, call parser, streaming) or the model's.
  intent — the case's own check: the right tool with the right values, or no call and the right text.
           A miss here with a good form is the model's choice.

Cases at depth put 60,000 / 150,000 tokens of llama.cpp source (bench/workloads/long250k.txt) into an
earlier tool result, so the call is written over a deep context (needs a server context of 262144).
"""
import argparse
import json
import pathlib
import sys
import time
import urllib.request

REPO = pathlib.Path(__file__).resolve().parent.parent
BASE = REPO / "bench/workloads/qwen-toolcall.json"
sys.path.insert(0, str(REPO / "tools"))  # `python3 -I` leaves the script's directory out
from toolcalls_cases import CONFIG, COUNTER, HELLO, ROOT, ROWS, STYLE, call, cases, deep_text  # noqa: E402

# ---- form ------------------------------------------------------------------------------------------
TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list,
         "null": type(None)}


def form(tools, raw):
    """Parsed calls [(name, args)] and the list of form errors of a reply's raw tool calls."""
    schema = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    calls, errors = [], []
    for c in raw:
        f = c.get("function") or {}
        name, args = f.get("name"), f.get("arguments")
        if name not in schema:
            errors.append(f"unknown tool {name!r}")
            continue
        try:
            a = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            errors.append(f"{name}: arguments are not JSON: {args!r:.120}")
            continue
        if not isinstance(a, dict):
            errors.append(f"{name}: arguments are not an object")
            continue
        s = schema[name]
        props = s.get("properties", {})
        errors += [f"{name}: required key {k} missing" for k in s.get("required", []) if k not in a]
        for k, v in a.items():
            if k not in props:
                errors.append(f"{name}: key {k} is not in the schema")
                continue
            t = props[k].get("type")
            ts = t if isinstance(t, list) else [t] if t else []
            if ts and not any(isinstance(v, TYPES[x]) and not (x in ("integer", "number") and isinstance(v, bool))
                              for x in ts):
                errors.append(f"{name}.{k}: {type(v).__name__}, schema says {t}")
            if "enum" in props[k] and v not in props[k]["enum"]:
                errors.append(f"{name}.{k}: {v!r} is not in the enum")
        calls.append((name, a))
    return calls, errors


# ---- the endpoint ----------------------------------------------------------------------------------
def ask(url, body, stream):
    """(message, finish reason, usage, timings, seconds); a streamed reply is put together here."""
    body = dict(body, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        if not stream:
            j = json.load(r)
            ch = j["choices"][0]
            return ch["message"], ch.get("finish_reason"), j.get("usage"), j.get("timings"), time.time() - t
        msg, calls, finish, usage, timings = {"content": "", "reasoning_content": ""}, {}, None, None, None
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            j = json.loads(line[5:])
            if "error" in j:
                raise RuntimeError(str(j["error"])[:300])
            usage, timings = j.get("usage") or usage, j.get("timings") or timings
            for ch in j.get("choices") or []:
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                for k in ("content", "reasoning_content"):
                    msg[k] += d.get(k) or ""
                for c in d.get("tool_calls") or []:
                    slot = calls.setdefault(c.get("index", 0), {"function": {"name": None, "arguments": ""}})
                    f = c.get("function") or {}
                    slot["function"]["name"] = f.get("name") or slot["function"]["name"]
                    slot["function"]["arguments"] += f.get("arguments") or ""
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
        return msg, finish, usage, timings, time.time() - t


def base():
    b = json.load(open(BASE))
    old = b["messages"][1]["content"][1]["text"].split("directory: ")[1].split("\n")[0]
    head = [dict(p, text=p["text"].replace(old, ROOT)) for p in b["messages"][1]["content"][:-1]]
    body = {k: b[k] for k in ("tools", "chat_template_kwargs", "reasoning_effort")}
    return body, b["messages"][0], head


def self_test():
    body, _, head = base()
    assert ROOT in head[1]["text"] and "/tmp/" not in head[1]["text"]
    cs = cases()
    assert len({n for n, *_ in cs}) == len(cs)
    good = {
        "read": [call(0, "read_file", file_path=f"{ROOT}/src/main.py")],
        "read-range": [call(0, "read_file", file_path=f"{ROOT}/server.log", offset=200, limit=60)],
        "write-code": [call(0, "write_file", file_path=f"{ROOT}/hello.py", content=HELLO)],
        "write-json": [call(0, "write_file", file_path=f"{ROOT}/config.json", content=json.dumps(CONFIG, indent=2))],
        "write-long": [call(0, "write_file", file_path=f"{ROOT}/data/items.csv", content=ROWS)],
        "edit": [call(0, "edit", file_path=f"{ROOT}/tally.py", old_string="    cnt = 0", new_string="    count = 0")],
        "edit-all": [call(0, "edit", file_path=f"{ROOT}/style.py", old_string="foo_bar", new_string="foo_baz",
                          replace_all=True)],
        "grep-regex": [call(0, "grep_search", pattern="fn\\s+\\w+_test\\(")],
        "shell-quotes": [call(0, "run_shell_command",
                              command="grep -c 'say \"hi\"' notes.txt && echo \"$HOME/done\"")],
        "deep-60k": [call(0, "run_shell_command", command=f"wc -l {ROOT}/vendor/llama-all.cpp"),
                     call(1, "read_file", file_path=f"{ROOT}/vendor/NOTES.md")],
        "after-error": [call(0, "glob", pattern="**/conf*.toml")],
    }
    by = {n: chk for n, _, _, chk in cs}
    for n, raw in good.items():
        calls, errors = form(body["tools"], raw)
        assert not errors and by[n](calls, "") is None, (n, errors, by[n](calls, ""))
    assert by["no-tool-math"]([], "17 × 23 = 391") is None and by["no-tool-math"]([], "390")
    assert by["answer-from-result"]([], "It declares 3.7.12.") is None
    calls, _ = form(body["tools"], [call(0, "edit", file_path=f"{ROOT}/style.py", old_string="foo_bar",
                                         new_string="foo_baz")])
    assert "4 times" in by["edit-all"](calls, "")
    bad = [call(0, "read_file", path="x"), call(1, "nope"), {"function": {"name": "glob", "arguments": "{\"pattern\":"}},
           call(2, "read_file", file_path="/a", offset="3"), call(3, "notebook_edit", notebook_path="/n", cell_type="x"),
           call(4, "run_shell_command", command="ls", is_background=1)]
    _, errors = form(body["tools"], bad)
    assert len(errors) == 7, errors
    assert len(deep_text(60_000)) < len(deep_text(150_000))
    print(f"toolcalls self-test: ok ({len(cs)} cases)")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--only", default="")
    p.add_argument("--max-tokens", type=int, default=4096)
    a = p.parse_args()
    body, system, head = base()
    body["max_tokens"] = a.max_tokens
    pick = set(filter(None, a.only.split(",")))
    out = open(a.out, "w")
    table, form_bad, intent_bad, differ, n_runs = [], 0, 0, 0, 0
    for name, text, history, check in cases():
        if pick and name not in pick:
            continue
        deep = name.startswith("deep-")
        first = {"role": "user", "content": head + [{"type": "text", "text": text}]}
        messages = [system, first] + history
        runs = [("greedy", False, dict(temperature=0)), ("greedy-stream", True, dict(temperature=0))]
        runs += [(f"seed{s}", True, dict(seed=s)) for s in range(1, (1 if deep else a.seeds) + 1)]
        marks, greedy = [], None
        for run, stream, extra in runs:
            row = {"case": name, "run": run}
            try:
                msg, finish, usage, timings, wall = ask(a.url, dict(body, messages=messages, **extra), stream)
            except Exception as e:  # noqa: BLE001 — a failed request is a row, the set goes on
                row.update(error=f"{type(e).__name__}: {e}"[:300], form=["request failed"], intent="request failed")
                msg = None
            if msg is not None:
                calls, errors = form(body["tools"], msg.get("tool_calls") or [])
                content = msg.get("content") or ""
                why = check(calls, content) if not errors else "form"
                if finish == "length":
                    why = why or "cut at max_tokens"
                row.update(form=errors, intent=why, finish=finish, calls=[[n, c] for n, c in calls], content=content,
                           reasoning_chars=len(msg.get("reasoning_content") or ""), usage=usage, wall_s=round(wall, 2),
                           timings={k: v for k, v in (timings or {}).items() if k != "round_ms"})
                if run == "greedy":
                    greedy = calls
                elif run == "greedy-stream" and calls != greedy:
                    row["differs_from_not_streamed"] = True
                    differ += 1
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_runs += 1
            form_bad += bool(row["form"])  # a call cut at max_tokens counts here too
            intent_bad += bool(row["intent"]) and not row["form"]
            marks.append("F" if row["form"] else "x" if row["intent"] else ".")
            if row["form"] or row["intent"]:
                print(f"  {name} {run}: {'; '.join(row['form']) or row['intent']}", flush=True)
        table.append((name, "".join(marks)))
        print(f"{name:20} {''.join(marks)}", flush=True)
    print(f"\nruns {n_runs} over {len(table)} cases (. pass, x intent, F form; order: greedy, greedy streamed, seeds)")
    print(f"form errors {form_bad}, intent misses with a good form {intent_bad}, "
          f"greedy streamed ≠ greedy not streamed {differ}")
    print(f"cases with every run passed: {sum(set(m) == {'.'} for _, m in table)} of {len(table)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
