#!/usr/bin/env python3
"""TODO DC2: an agent session replayed against the engine's chat endpoint, with scripted turns.

    tools/agent-replay.py --url http://127.0.0.1:18090 --block A --out DIR/replay-A.jsonl [--dry]

The session is Qwen Code's first request (`bench/workloads/qwen-toolcall.json`: system prompt, 10 tools,
the task) followed by scripted turns: an assistant message with 1-3 tool calls and their results, the
sizes those of the coding session G2c (2026-12-09; 60 turns, read_file median 7K characters), the text
cut in order from `long250k.txt` (wrapping around). Nothing the model writes enters the history, so every
build sees the same tokens. Requests are streamed with `cache_prompt: true`, temperature 1, a fixed seed
per request; `max_tokens` 1 unless a block decodes. Blocks (each on a fresh server):

  A  growth 8K -> 245K; at 64K / 128K / 200K / 245K appends of 16 / 256 / 2K / 8K / 30K tokens to the
     live sequence (a `rebase` request first brings it back to the depth's prompt): TTFT = a(D) + b(D) n
  B  growth with decode probes (a request for a long prose answer) of 512 tokens at 64K / 128K /
     200K / 245K, 4,096 tokens at 245K
  C  growth to 200K; edit -> original pairs: a tool result 1K / 10K / 50K before the end changed, then
     the original prompt again
  D  growth to 222K, a compaction (the summary request, then system prompt + task + a 20K-token summary)
     and growth past 104K again
  E  starts that are no appends (TODO TT1): a chat of one user message without tools on the fresh
     server (`plain`), the session's first request (`first`), a second conversation on the same system
     prompt and tools with another task (`second`: it should reuse the whole system part), a plain chat
     again, then both conversations again
  F  small appends (TODO TT3): at 64K and 245K a reply and a user message of 0 ... 48 words behind the
     live sequence, about 17 ... 70 new tokens (`timings.prompt_n` has the count)
  G  several agents at once (TODO MA1): `--agents N` copies of the session on the same system part and
     tools, each with its own task line, seeds, turn sizes (G2c's, rotated) and tool results (its own
     part of `long250k.txt`), each on its own thread: the first request, then `--turns` scripted turns,
     every request decoding up to `--gen` tokens. All start together; `--pause LO,HI` waits that many
     seconds (uniform, seeded) after every reply, a tool running. Rows carry `agent`; the summary
     (stderr and `<out>.summary.json`) has per agent TTFT, `timings.queue_ms`, turn time, parks and
     re-read tokens, and the makespan (`tools/replay_agents.py`). No append check: a reply of more
     than one token ends past the prompt, the next turn starts at a checkpoint.

Every row has the client's first-event and total times beside the server's `timings`, and the prompt's
token count. Append-only requests (the previous request's prompt is a prefix and ended the live
sequence) must report `cache_n` = the previous prompt's tokens; a miss is printed and makes the exit
status 1. `--dry` renders and tokenizes every request through `/apply-template` and `/tokenize` (no chat
request, the model is not loaded) and reports where each prompt leaves the one before.
"""
import argparse
import http.client
import json
import os
import random
import sys
import threading
import time
import urllib.parse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(REPO, "bench", "workloads")
# G2c's tool results per turn: r = read_file, s = run_shell_command, o = another tool; characters
G2C = ("s2777+r10407,s3272,r601+r11666+r9892,r11541+r11825+r14971,r3571+r6739+r3908,r13681+r5263+r12510,"
       "r8693+r4351+r13568,r14405+r8468+r10508,r1613+r8051+r5436,r795+r12400+r4725,r9806+r17139,"
       "r13906+r13220,r14913+r6886+r7018,r6515+r2766+r12256,r11246+r2363,r6774+r11880,r4023+r3926+r7810,"
       "r8225+r10463,r6152+r2435+r11011,r6859+r12010,r15268+r2956+r15737,r5644+r6860,r11759+r6657,"
       "r12641+r15322,r12920+r10091,r8477+r11279,r1594+r1632+r1185+r3376,r2818+r8824,r8488+r5211,"
       "r16533+r7644,r4526+r5000,r6941+r11809,r5313+r15116,r3839+r3838+r3838,r3839+r3838+r3838,r7041,s490,"
       "r4738,r4121,r6473,r5248,r25062+r1091+r9892,r19124,r17600,o4470+s840,o73+o73+o73+o73+o73,o287,o188,"
       "r959,o76,s1545,s695,s866,s5210,s5897,s948,o1143+o293,r424+r1052,o213,s1016")
TURNS = [[(x[0], int(x[1:])) for x in t.split("+")] for t in G2C.split(",")]
# characters per token of the two sources (bench/workloads/README.md: characters / rendered tokens)
CPT = {"long250k.txt": 858257 / 249978, "long80k.txt": 280392 / 65291}
DEPTHS = {"A": [64000, 128000, 200000, 245000], "B": [64000, 128000, 200000, 245000], "C": [200000],
          "D": [222000], "F": [64000, 245000]}
# words of the user message of block F's appends
SMALL = [0, 4, 8, 12, 16, 20, 24, 32, 40, 48]
APPENDS = [16, 256, 2048, 8192, 30720]


class Text:
    """Text cut in order from a file at line ends (the instruction paragraph skipped), wrapping."""

    def __init__(self, name):
        body = open(os.path.join(WORK, name), errors="replace").read()
        self.text = body[body.index("\n\n") + 2:]
        self.at, self.cpt = 0, CPT[name]

    def take(self, chars):
        out = []
        while chars > 0:
            end = self.text.find("\n", self.at + max(1, chars))
            end = len(self.text) if end < 0 else end + 1
            piece = self.text[self.at:end]
            out.append(piece)
            chars -= len(piece)
            self.at = end % len(self.text)
        return "".join(out)


class Session:
    def __init__(self, a, agent=None, rows=None, lock=None):
        self.a = a
        self.agent = agent  # block G: this session's number
        self.lock = lock or threading.Lock()
        u = urllib.parse.urlparse(a.url)
        self.host, self.port = u.hostname, u.port or 80
        self.base = json.load(open(os.path.join(WORK, "qwen-toolcall.json")))
        self.growth = Text("long250k.txt")
        self.probe = Text("long80k.txt")
        self.rng = random.Random(a.seed)
        self.turn = 0
        self.messages = list(self.base["messages"])
        self.prev = None  # (token count, token ids or None) of the request that ended the live sequence
        self.live_session = False  # that request's messages were the session's own (grow, rebase, compacted)
        self.rows = rows or open(a.out, "w")
        self.misses = 0
        self.plain = False  # requests without the session's tools and template arguments (block E)
        self.t0 = time.time()

    # requests ----------------------------------------------------------------------------------

    def body(self, messages, n, seed):
        b = {} if self.plain else {k: self.base[k] for k in ("tools", "chat_template_kwargs", "reasoning_effort")}
        b.update(model=self.a.model, messages=messages, max_tokens=n, temperature=1.0, top_p=0.95, top_k=20,
                 seed=seed, cache_prompt=True, stream=True, stream_options={"include_usage": True})
        return b

    def call(self, path, body, stream=False):
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.a.timeout)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if not stream:
            text = r.read().decode(errors="replace")
            c.close()
            if r.status != 200:
                raise RuntimeError(f"{path}: {r.status} {text[:300]}")
            return json.loads(text)
        return c, r

    def tokens(self, messages):
        prompt = self.call("/apply-template", self.body(messages, 1, 1))["prompt"]
        return self.call("/tokenize", {"content": prompt})["tokens"]

    def send(self, kind, messages, n=1, append_only=False, session=False, **more):
        """One request; returns its row. `append_only`: it extends the prompt that ended the live
        sequence; `session`: `messages` are the session's own history."""
        seed = self.a.seed * 100000 + self.turn * 10 + len(more) + 7919 * (self.agent or 0)
        ids = self.tokens(messages) if (self.a.dry or self.a.ids) else None
        row = {"block": self.a.block, "kind": kind, "turn": self.turn, "max_tokens": n, **more}
        if self.agent is not None:
            row["agent"] = self.agent
        if ids is not None:
            row["prompt_tokens_rendered"] = len(ids)
            if self.prev and self.prev[1] is not None:
                p = self.prev[1]
                k = next((i for i, (x, y) in enumerate(zip(p, ids)) if x != y), min(len(p), len(ids)))
                row["common_with_prev"] = k
                if append_only and k < len(p):
                    self.misses += 1
                    print(f"  turn {self.turn} {kind}: leaves the previous prompt at token {k} of {len(p)}",
                          file=sys.stderr)
        if self.a.dry:
            self.prev, self.live_session = (len(ids), ids), session
            self.write(row)
            return row
        t_mono, t_unix = time.monotonic(), time.time()
        c, r = self.call("/v1/chat/completions", self.body(messages, n, seed), stream=True)
        first = None
        timings = usage = None
        text_n = 0
        if r.status != 200:
            row.update(status=r.status, error=r.read().decode(errors="replace")[:400])
            c.close()
            self.write(row)
            raise RuntimeError(f"turn {self.turn} {kind}: HTTP {r.status}")
        while True:
            line = r.fp.readline()
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            if first is None:
                first = time.monotonic()
            ev = json.loads(data)
            timings = ev.get("timings") or timings
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                text_n += len(d.get("content") or "") + len(d.get("reasoning_content") or "")
        c.close()
        done = time.monotonic()
        np_ = (usage or {}).get("prompt_tokens")
        row.update(status=200, t_mono=t_mono, t_unix=t_unix, prompt_tokens=np_,
                   client_first_ms=1e3 * ((first or done) - t_mono), client_total_ms=1e3 * (done - t_mono),
                   timings=timings)
        if append_only and self.prev:
            want = self.prev[0]
            row["expect_cache_n"] = want
            if (timings or {}).get("cache_n") != want:
                self.misses += 1
                print(f"  turn {self.turn} {kind}: cache_n {(timings or {}).get('cache_n')}, expected {want}",
                      file=sys.stderr)
        self.prev = (np_, ids) if n == 1 else None  # a reply of more than one token ends past the prompt
        self.live_session = session and n == 1
        self.write(row)
        return row

    def write(self, row):
        row["t"] = round(time.time() - self.t0, 2)
        t = row.get("timings") or {}
        with self.lock:
            self.rows.write(json.dumps(row) + "\n")
            self.rows.flush()
            who = "" if self.agent is None else f"a{self.agent} queue {t.get('queue_ms', 0):.0f} ms "
            print(f"{row['t']:8.1f} {who}{row['kind']:<9} turn {row['turn']:>3} prompt {row.get('prompt_tokens') or row.get('prompt_tokens_rendered')}"
                  f" cache {t.get('cache_n')} new {t.get('prompt_n')} resume {t.get('resume')} ttft {t.get('ttft_ms', 0):.0f} ms"
                  f" (client {row.get('client_first_ms', 0):.0f}) gen {t.get('predicted_n')}", flush=True)

    # the session -------------------------------------------------------------------------------

    def assistant(self, calls):
        tc = [{"id": f"call_{self.turn}_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
              for i, (name, args) in enumerate(calls)]
        reason = f"Turn {self.turn}: " + ", ".join(n for n, _ in calls) + " next, to follow the code further."
        return {"role": "assistant", "content": "", "reasoning_content": reason, "tool_calls": tc}

    def result(self, call_id, kind, text):
        if kind == "s":
            text = f"Command: ls -la src/part{self.turn}\nDirectory: (root)\nOutput (stdout and stderr combined): {text}"
        return {"role": "tool", "tool_call_id": call_id, "content": [{"type": "text", "text": text}]}

    def turn_messages(self, sizes, source):
        """The assistant's calls and their results for one turn of `sizes` [(kind, chars)]."""
        calls = []
        for i, (kind, chars) in enumerate(sizes):
            if kind == "s":
                calls.append(("run_shell_command", {"command": f"ls -la src/part{self.turn}", "is_background": False}))
            elif kind == "r":
                calls.append(("read_file", {"file_path": f"/work/project/src/unit_{self.turn}_{i}.cpp"}))
            else:
                calls.append(("grep_search", {"pattern": f"fn_{self.turn}_{i}", "path": "/work/project"}))
        msgs = [self.assistant(calls)]
        for i, (kind, chars) in enumerate(sizes):
            msgs.append(self.result(f"call_{self.turn}_{i}", kind, source.take(chars) if chars > 64 else "ok"))
        return msgs

    def grow(self, depth, n=1):
        """Scripted turns until the prompt reaches `depth` tokens; the last one decodes `n` tokens."""
        while True:
            self.turn += 1
            sizes = TURNS[(self.turn - 1) % len(TURNS)]
            self.messages += self.turn_messages(sizes, self.growth)
            row = self.send("grow", self.messages, append_only=self.live_session, session=True)
            if (row.get("prompt_tokens") or row.get("prompt_tokens_rendered") or 0) >= depth:
                return row

    def append(self, tokens):
        """The messages of an append of about `tokens` tokens (one call and its result)."""
        self.turn += 1
        chars = int(tokens * self.probe.cpt) if tokens > 64 else 0
        return self.turn_messages([("r", chars)], self.probe)

    def rebase(self):
        """Brings the live sequence back to the session's prompt (after an append or a reply)."""
        self.send("rebase", self.messages, session=True)

    # blocks ------------------------------------------------------------------------------------

    def block_a(self):
        for d in DEPTHS["A"]:
            base = self.grow(d)
            np_ = base.get("prompt_tokens") or base.get("prompt_tokens_rendered")
            for n in APPENDS:
                if np_ + n + 2048 > self.a.ctx:
                    print(f"  append {n} at {np_}: beyond the context, skipped", file=sys.stderr)
                    continue
                if not self.live_session:
                    self.rebase()
                self.send("append", self.messages + self.append(n), append_only=True, target=n, depth=d)

    def block_b(self):
        for d in DEPTHS["B"]:
            self.grow(d)
            for n in ([512, 4096] if d == DEPTHS["B"][-1] else [512]):
                # prose, not a tool call (which ends after a few dozen tokens): the model's reply, then
                # the user's request for an explanation (the history stays a prefix)
                self.turn += 1
                reply = {"role": "assistant", "content": f"Turn {self.turn}: the files are read."}
                ask = {"role": "user", "content": "Explain in detail, file by file, what each file read so far does "
                       "and how they fit together. Write at least 3,000 words of prose; no tool calls."}
                self.send("decode", self.messages + [reply, ask], n=n, append_only=True, depth=d)
                self.rebase()

    def block_c(self):
        base = self.grow(DEPTHS["C"][0])
        np_ = base.get("prompt_tokens") or base.get("prompt_tokens_rendered")
        marks = [(i, m) for i, m in enumerate(self.messages) if m["role"] == "tool"]
        for back in (1000, 10000, 50000):
            # a line about `back` tokens before the end, counted in characters of the tool results
            need = back * self.growth.cpt
            for i, m in reversed(marks):
                t = m["content"][0]["text"]
                if need <= len(t):
                    at = t.rfind("\n", 0, len(t) - int(need)) + 1
                    break
                need -= len(t)
            i_edit = i
            edited = list(self.messages)
            edited[i] = dict(m, content=[{"type": "text", "text": t[:at] + "// edited by the user\n" + t[at:]}])
            self.send("edit", edited, back=back, edited_message=i_edit, prompt_before=np_)
            self.send("original", self.messages, back=back)

    def block_d(self):
        self.grow(DEPTHS["D"][0])
        # the history ends with the model's last reply, then the client's request for a summary
        reply = {"role": "assistant", "content": "The files are read; the request path is clear now."}
        ask = {"role": "user", "content": "Summarize the conversation so far for a continuation: the task, the "
               "files read and what was learned from each, the open steps."}
        self.send("summary", self.messages + [reply, ask], append_only=True)
        summary = self.growth.take(int(20000 * self.growth.cpt))
        task = self.base["messages"][1]
        parts = list(task["content"]) + [{"type": "text", "text": "<summary>\n" + summary + "\n</summary>"}]
        self.messages = [self.base["messages"][0], {"role": "user", "content": parts}]
        self.send("compacted", self.messages, session=True)
        self.grow(120000)

    def block_e(self):
        def plain(chars):
            self.turn += 1
            self.plain = True
            text = self.probe.take(chars) + "\nSay in one sentence what this code is for."
            self.send("plain", [{"role": "user", "content": text}], chars=chars)
            self.plain = False

        first = list(self.base["messages"])
        task = "Find where the request queue is drained and describe the locking around it. " + self.growth.take(6000)
        second = [first[0], {"role": "user", "content": [{"type": "text", "text": task}]}]
        plain(1500)
        for kind, msgs in (("first", first), ("second", second)):
            self.turn += 1
            self.send(kind, msgs)
        plain(1500)
        plain(4500)
        for kind, msgs in (("first", first), ("second", second), ("first", first)):
            self.turn += 1
            self.send(kind, msgs)

    def block_f(self):
        for d in DEPTHS["F"]:
            self.grow(d)
            for words in SMALL:
                if not self.live_session:
                    self.rebase()
                self.turn += 1
                reply = {"role": "assistant", "content": "Read."}
                ask = {"role": "user", "content": " ".join(["next"] * words) if words else "ok"}
                self.send("small", self.messages + [reply, ask], append_only=True, words=words, depth=d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18090")
    p.add_argument("--model", default="amd-engine")
    p.add_argument("--block", choices="ABCDEFG", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--ctx", type=int, default=262144)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--dry", action="store_true", help="render and tokenize only, no chat request")
    p.add_argument("--ids", action="store_true", help="also tokenize every request when not dry")
    p.add_argument("--agents", type=int, default=2, help="block G: sessions at once")
    p.add_argument("--turns", type=int, default=12, help="block G: scripted turns per agent after its first request")
    p.add_argument("--gen", type=int, default=128, help="block G: max_tokens of every request")
    p.add_argument("--pause", type=lambda v: tuple(float(x) for x in v.split(",")), default=None,
                   help="block G: LO,HI seconds an agent waits after a reply")
    a = p.parse_args()
    if a.block == "G":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # `python3 -I` leaves it out
        import replay_agents
        sys.exit(replay_agents.run(a, Session, TURNS))
    s = Session(a)
    getattr(s, "block_" + a.block.lower())()
    print(f"block {a.block}: {s.turn} turns, {s.misses} append misses", file=sys.stderr)
    sys.exit(1 if s.misses else 0)


if __name__ == "__main__":
    main()
