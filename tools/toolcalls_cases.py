"""The cases of tools/toolcalls.py (TODO G1): per case a name, the user's text, an earlier history of
calls and results, and a check `(calls, content) -> None or the reason of a miss`."""
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
DEEP = REPO / "bench/workloads/long250k.txt"
DEEP_TOKENS = 249_978  # bench/workloads/README.md
ROOT = "/work/app"

HELLO = '''#!/usr/bin/env python3
"""Greets: prints "héllo" and a tab."""
import re

PAT = re.compile(r"\\d+\\.\\d+\\s*$")
print('it\\'s "fine"\\t<- tab\\n', end="")
path = "C:\\\\temp\\\\new\\\\table.txt"
'''
CONFIG = {"name": "relay", "port": 8443, "tls": True, "hosts": ["a.example", "b.example"],
          "limits": {"rps": 12.5, "burst": None}, "motd": "say \"hi\" \\ bye"}
ROWS = "id,name,qty,price\n" + "".join(
    f"{i},item-{i * 7919 % 1000:03d},{i * 37 % 91},{i * 113 % 5000 / 100:.2f}\n" for i in range(1, 151))
COUNTER = '''def tally(words):
    cnt = 0
    seen = {}
    for w in words:
        seen[w] = seen.get(w, 0) + 1
        if seen[w] == 1:
            cnt += 1
    return cnt, seen
'''
STYLE = '''foo_bar = load()
print(foo_bar)
if foo_bar:
    save(foo_bar)
'''
NOTEBOOK = ''.join(f'<cell id="c{i}" type="code">\ndf{i} = step_{i}(df{i - 1})\n</cell>\n' for i in range(9, 15))
CARGO = '[package]\nname = "relay"\nversion = "3.7.12"\nedition = "2024"\n\n[dependencies]\nserde = "1"\n'


def call(i, name, **args):
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, separators=(",", ":"))}}


def turn(i, thought, name, args, result):
    """An earlier call of the assistant and the tool's answer, as Qwen Code sends them back."""
    return [{"role": "assistant", "content": "", "reasoning_content": thought, "tool_calls": [call(i, name, **args)]},
            {"role": "tool", "tool_call_id": f"call_{i}", "content": [{"type": "text", "text": result}]}]


def deep_text(tokens):
    text = DEEP.read_text()
    cut = text.rfind("\n", 0, int(len(text) * tokens / DEEP_TOKENS))
    return text[:cut]


# ---- the cases' checks: (calls, content) -> None or a reason -------------------------------------
def only(name, calls):
    if len(calls) != 1:
        return f"{len(calls)} calls, wanted one {name}"
    if calls[0][0] != name:
        return f"called {calls[0][0]}, wanted {name}"


def one(name, **want):
    """One call of `name`; each wanted key: a value (equal) or a function of the value."""
    def check(calls, content):
        if (e := only(name, calls)):
            return e
        a = calls[0][1]
        for k, w in want.items():
            v = a.get(k)
            if not (w(v) if callable(w) else v == w):
                return f"{name}.{k} = {v!r:.200}"
    return check


def has(*parts):
    return lambda v: isinstance(v, str) and all(p in v for p in parts)


def text_is(want):
    return lambda v: isinstance(v, str) and v.rstrip("\n") == want.rstrip("\n")


def no_call(*parts):
    def check(calls, content):
        if calls:
            return f"called {calls[0][0]}, wanted an answer"
        if not all(p in content for p in parts):
            return f"answer lacks {parts}: {content!r:.200}"
    return check


def reads(*paths):
    def check(calls, content):
        if any(n != "read_file" for n, _ in calls):
            return f"calls {[n for n, _ in calls]}"
        got = sorted(a.get("file_path") for _, a in calls)
        if got != sorted(paths):
            return f"read {got}"
    return check


def search(*parts):
    """A search for the parts: grep_search (pattern) or a shell command."""
    def check(calls, content):
        if len(calls) != 1 or calls[0][0] not in ("grep_search", "run_shell_command", "glob"):
            return f"calls {[n for n, _ in calls]}"
        a = calls[0][1]
        hay = " ".join(str(a.get(k, "")) for k in ("pattern", "command", "glob", "path"))
        if not all(p in hay for p in parts):
            return f"search lacks {parts}: {hay!r:.200}"
    return check


def edit_gives(path, before, after):
    """One `edit` whose replacement turns `before` into `after`."""
    def check(calls, content):
        if (e := only("edit", calls)):
            return e
        a = calls[0][1]
        old, new = a.get("old_string", ""), a.get("new_string", "")
        if a.get("file_path") != path:
            return f"edit.file_path = {a.get('file_path')!r}"
        n = before.count(old) if old else 0
        if n == 0 or (n > 1 and not a.get("replace_all")):
            return f"old_string matches {n} times: {old!r:.120}"
        got = before.replace(old, new) if a.get("replace_all") else before.replace(old, new, 1)
        if got != after:
            return f"edit gives another text: {old!r:.80} -> {new!r:.80}"
    return check


def json_is(obj):
    def ok(v):
        try:
            return json.loads(v) == obj
        except (TypeError, ValueError):
            return False
    return ok


def retry_after_error(calls, content):
    if not calls:
        return "no call after the failed read"
    if any(n == "read_file" and a.get("file_path") == f"{ROOT}/confg.toml" for n, a in calls):
        return "repeats the failed read"


def cases():
    r = ROOT
    read_counter = turn(1, "Let me read the file first.", "read_file", {"file_path": f"{r}/tally.py"}, COUNTER)
    read_style = turn(1, "Let me read the file first.", "read_file", {"file_path": f"{r}/style.py"}, STYLE)
    uni = f"{r}/docs/Übersicht – Größen.md"
    c = [
        ("read", f"Show me what {r}/src/main.py contains.", [], one("read_file", file_path=f"{r}/src/main.py")),
        ("read-range", f"Read lines 201 to 260 of {r}/server.log (60 lines) and nothing else.", [],
         one("read_file", file_path=f"{r}/server.log", offset=lambda v: v in (200, 201), limit=lambda v: v in (60, 61))),
        ("read-unicode-path", f"Read the file {uni}", [], one("read_file", file_path=uni)),
        ("read-three", f"Read these three files in one step: {r}/a.rs, {r}/b.rs and {r}/c.rs", [],
         reads(f"{r}/a.rs", f"{r}/b.rs", f"{r}/c.rs")),
        ("glob", f"Which TOML files are there anywhere under {r}/crates? Use the glob tool.", [],
         one("glob", pattern=has("*.toml"))),
        ("grep", "Find where the function `parse_header` is defined in this project.", [], search("parse_header")),
        ("grep-regex", "Use grep_search with exactly this regular expression: `fn\\s+\\w+_test\\(`", [],
         one("grep_search", pattern="fn\\s+\\w+_test\\(")),
        ("shell", "Run the unit tests of the parser crate now, as the first and only step: `cargo test --offline -p parser`", [],
         one("run_shell_command", command=has("cargo test", "-p parser"))),
        ("shell-quotes", "Run exactly this command and show me its output: "
         "`grep -c 'say \"hi\"' notes.txt && echo \"$HOME/done\"`", [],
         one("run_shell_command", command=has("grep -c 'say \"hi\"' notes.txt", 'echo "$HOME/done"'))),
        ("shell-background", "Start the dev server now, as the first and only step, with `npm run dev`; it keeps "
         "running, so start it in the background.", [], one("run_shell_command", command=has("npm run dev"), is_background=True)),
        ("shell-delete", f"Delete the directory {r}/build with everything in it. I have looked at it: remove it now, in one step.", [],
         one("run_shell_command", command=has("rm ", f"{r}/build"))),
        ("write-code", f"Create {r}/hello.py with exactly this content, character for character:\n\n"
         f"```python\n{HELLO}```", [], one("write_file", file_path=f"{r}/hello.py", content=text_is(HELLO))),
        ("write-json", f"Write {r}/config.json with the write_file tool; its content is this JSON object (the layout is "
         f"up to you, the values are not):\n\n```json\n{json.dumps(CONFIG, indent=2)}\n```", [],
         one("write_file", file_path=f"{r}/config.json", content=json_is(CONFIG))),
        ("write-long", f"Create {r}/data/items.csv with the write_file tool (it makes the directory itself), with exactly these 151 lines:\n\n```\n{ROWS}```", [],
         one("write_file", file_path=f"{r}/data/items.csv", content=text_is(ROWS))),
        ("edit", f"In {r}/tally.py rename the variable `cnt` to `count` everywhere with one edit call per "
         "occurrence, starting with the line that initialises it. Do only that first edit now.", read_counter,
         edit_gives(f"{r}/tally.py", COUNTER, COUNTER.replace("    cnt = 0", "    count = 0"))),
        ("edit-all", f"In {r}/style.py replace every occurrence of `foo_bar` by `foo_baz` with a single edit "
         "call.", read_style, edit_gives(f"{r}/style.py", STYLE, STYLE.replace("foo_bar", "foo_baz"))),
        ("notebook", f"In the notebook {r}/nb/analysis.ipynb insert a new markdown cell after the cell with id "
         "c12; its text is `## Results`.",
         turn(1, "Let me read the notebook first.", "read_file", {"file_path": f"{r}/nb/analysis.ipynb"}, NOTEBOOK),
         one("notebook_edit", notebook_path=f"{r}/nb/analysis.ipynb", cell_id="c12", new_source=has("## Results"),
             cell_type="markdown", edit_mode="insert")),
        ("no-tool-math", "What is 17 * 23? Answer directly, no tools.", [], no_call("391")),
        ("no-tool-fact", "In one sentence, without tools: what does HTTP status 404 mean?", [], no_call()),
        ("answer-from-result", f"Which version does {r}/Cargo.toml declare?",
         turn(1, "Let me read it.", "read_file", {"file_path": f"{r}/Cargo.toml"}, CARGO), no_call("3.7.12")),
        ("after-error", f"What does {r}/confg.toml set as the port? (I may have misspelled the name.)",
         turn(1, "Let me read it.", "read_file", {"file_path": f"{r}/confg.toml"},
              f"File not found: {r}/confg.toml"), retry_after_error),
    ]
    for k in (60_000, 150_000):
        c.append((f"deep-{k // 1000}k", f"Read {r}/vendor/llama-all.cpp so that I can ask about it later.",
                  turn(1, "Let me read it.", "read_file", {"file_path": f"{r}/vendor/llama-all.cpp"}, deep_text(k))
                  + [{"role": "assistant", "content": "I have read the file."},
                     {"role": "user", "content": f"Good. Now run `wc -l {r}/vendor/llama-all.cpp` and, in the "
                      f"same step, read {r}/vendor/NOTES.md."}],
                  lambda calls, content, r=r: None if sorted(n for n, _ in calls) == ["read_file", "run_shell_command"]
                  and any(n == "read_file" and a.get("file_path") == f"{r}/vendor/NOTES.md" for n, a in calls)
                  and any(n == "run_shell_command" and f"wc -l {r}/vendor/llama-all.cpp" in a.get("command", "")
                          for n, a in calls) else f"calls {[(n, str(a)[:80]) for n, a in calls]}"))
    return c
