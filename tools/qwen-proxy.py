#!/usr/bin/env python3
"""Pass-through between Qwen Code and the engine server that logs one JSON line per request (TODO W1;
from bench/results/G2-20261208/proxy.py, whose reply parser kept one event and so lost `timings`).

    tools/qwen-proxy.py <listen port> <upstream port> <log.jsonl>
    tools/qwen-proxy.py --self-test

Per request: when it came, time to the first byte and to the end, sizes; of the request body the
characters per role, tool results, cleared tool results and a hash of the system prompt (main
conversation or side query); of the reply the server's `timings` and `usage`, each from the event
that carries it (the server sends `timings` on the finish chunk and `usage` on a chunk of its own
after it), the tool results that are new in this request (tool, characters, whether it is
`read_file`'s stub for a repeated read) and the number of stubs in the whole history, and what the
stream shows of the answer's parts: characters and delta events of reasoning,
content and tool-call arguments, the number of tool calls, the finish reason. No message text is stored.

Prefill and decode then come from `timings.prompt_ms` / `predicted_ms`, not from the request's wall
time. The stream does not show tokens per part: `usage.completion_tokens` is the total; the parts'
characters give their shares.
"""
import hashlib
import http.client
import http.server
import json
import sys
import threading
import time


STUB = "Wasted call"  # read_file's answer to a repeated read of an unchanged file (TODO W3)


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def request_summary(body):
    """What a chat request body holds, without its text."""
    b = json.loads(body)
    msgs = b.get("messages", [])
    sys_text = text_of(msgs[0].get("content")) if msgs and msgs[0].get("role") == "system" else ""
    chars = {}
    for m in msgs:
        n = len(text_of(m.get("content")))
        for c in m.get("tool_calls") or []:
            n += len(json.dumps(c.get("function", {}).get("arguments", "")))
        n += len(m.get("reasoning_content") or "")
        chars[m.get("role", "?")] = chars.get(m.get("role", "?"), 0) + n
    # the results after the last assistant message are the ones this request brings in
    names = {c.get("id"): c.get("function", {}).get("name") for m in msgs for c in m.get("tool_calls") or []}
    last = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=-1)
    new = [[names.get(m.get("tool_call_id"), "?"), len(text_of(m.get("content"))), STUB in text_of(m.get("content"))]
           for m in msgs[last + 1:] if m.get("role") == "tool"]
    return dict(
        new_results=new,
        stubs=sum(STUB in text_of(m.get("content")) for m in msgs if m.get("role") == "tool"),
        messages=len(msgs),
        tools=len(b.get("tools") or []),
        tools_chars=len(json.dumps(b.get("tools") or [])),
        stream=bool(b.get("stream")),
        max_tokens=b.get("max_tokens"),
        reasoning_effort=b.get("reasoning_effort"),
        system_sha=hashlib.sha256(sys_text.encode()).hexdigest()[:12],
        system_chars=len(sys_text),
        role_chars=chars,
        tool_result_chars=chars.get("tool", 0),
        cleared=sum("[Old tool result content cleared]" in text_of(m.get("content")) for m in msgs),
        last_role=msgs[-1].get("role") if msgs else None,
    )


class Reply:
    """Reads a reply as it passes: server-sent events (any split into chunks) or one JSON object."""

    def __init__(self):
        self.buf = b""
        self.whole = []
        self.sse = None
        self.rec = {"reasoning_chars": 0, "content_chars": 0, "call_chars": 0,
                    "reasoning_events": 0, "content_events": 0, "call_events": 0, "calls": 0}

    def feed(self, chunk):
        if self.sse is None:
            # decided on the first five bytes, however the reply is cut
            self.buf += chunk
            head = self.buf.lstrip()
            if len(head) < 5:
                return
            self.sse = head.startswith(b"data:")
            chunk, self.buf = self.buf, b""
        if not self.sse:
            if sum(map(len, self.whole)) < 64 << 20:
                self.whole.append(chunk)
            return
        self.buf += chunk
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            self.line(line)

    def line(self, line):
        line = line.strip()
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        try:
            self.event(json.loads(data))
        except ValueError:
            pass

    def part(self, kind, text):
        if text:
            self.rec[f"{kind}_chars"] += len(text)
            self.rec[f"{kind}_events"] += 1

    def event(self, j):
        if not isinstance(j, dict):
            return
        # each of the two from the event that carries it: a later event without it does not erase it
        if isinstance(j.get("timings"), dict):
            self.rec["timings"] = {k: v for k, v in j["timings"].items() if k != "round_ms"}
        if isinstance(j.get("usage"), dict):
            self.rec["usage"] = j["usage"]
        if "error" in j:
            self.rec["error"] = str(j["error"])[:200]
        for ch in j.get("choices") or []:
            if ch.get("finish_reason"):
                self.rec["finish_reason"] = ch["finish_reason"]
            d = ch.get("delta") or ch.get("message") or {}
            self.part("reasoning", d.get("reasoning_content"))
            self.part("content", d.get("content"))
            for c in d.get("tool_calls") or []:
                f = c.get("function") or {}
                if f.get("name"):
                    self.rec["calls"] += 1
                self.part("call", f.get("arguments") if isinstance(f.get("arguments"), str) else None)

    def result(self):
        if self.sse is None:
            self.sse, self.whole = False, [self.buf]
        if self.sse:
            self.line(self.buf)
        elif self.whole:
            try:
                self.event(json.loads(b"".join(self.whole)))
            except ValueError:
                pass
        return self.rec


def self_test():
    ev = lambda o: b"data: " + json.dumps(o).encode() + b"\n\n"
    delta = lambda d: {"choices": [{"index": 0, "delta": d, "finish_reason": None}]}
    timings = {"cache_n": 7000, "prompt_n": 120, "prompt_ms": 60.0, "predicted_n": 9, "predicted_ms": 30.0,
               "round_ms": [1, 2, 3]}
    usage = {"prompt_tokens": 7120, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 7000}}
    stream = b"".join([
        ev(delta({"role": "assistant", "content": None})),
        ev(delta({"reasoning_content": "think "})),
        ev(delta({"reasoning_content": "more"})),
        ev(delta({"content": "answer"})),
        ev(delta({"tool_calls": [{"index": 0, "id": "c0", "function": {"name": "read", "arguments": ""}}]})),
        ev(delta({"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\": \"a\"}"}}]})),
        # the finish chunk carries `timings`, the chunk after it `usage` and no choices
        ev({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "timings": timings}),
        ev({"choices": [], "usage": usage}),
        b"data: [DONE]\n\n",
    ])
    want = {"reasoning_chars": 10, "content_chars": 6, "call_chars": 13, "reasoning_events": 2,
            "content_events": 1, "call_events": 1, "calls": 1, "finish_reason": "tool_calls", "usage": usage,
            "timings": {k: v for k, v in timings.items() if k != "round_ms"}}
    # whole, byte by byte, and in chunks that cut events and lines anywhere
    for size in (len(stream), 1, 7, 64, 1000):
        r = Reply()
        for i in range(0, len(stream), size):
            r.feed(stream[i:i + size])
        got = r.result()
        assert got == want, (size, got)
    # the old parser's case: only the last event with either key was kept
    r = Reply()
    r.feed(ev({"choices": [], "usage": usage}))
    assert "timings" not in r.result()
    # not streamed: one JSON object with both
    r = Reply()
    body = json.dumps({"choices": [{"index": 0, "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": "hi", "reasoning_content": "abc"}}],
                       "timings": timings, "usage": usage}).encode()
    r.feed(body[:20])
    r.feed(body[20:])
    got = r.result()
    assert (got["content_chars"], got["reasoning_chars"], got["finish_reason"]) == (2, 3, "stop"), got
    assert got["usage"] == usage and got["timings"]["prompt_ms"] == 60.0
    req = request_summary(json.dumps({"stream": True, "reasoning_effort": "high", "tools": [{"a": 1}], "messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {"role": "assistant", "content": "", "reasoning_content": "hm",
         "tool_calls": [{"function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "content": "[Old tool result content cleared]"},
        {"role": "tool", "content": "12345"},
    ]}))
    assert req["role_chars"] == {"system": 3, "user": 5, "assistant": 6, "tool": 38}, req["role_chars"]
    assert (req["cleared"], req["tool_result_chars"], req["last_role"], req["messages"]) == (1, 38, "tool", 5)
    req = request_summary(json.dumps({"messages": [
        {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "Wasted call — file x unchanged since it was last read"},
        {"role": "assistant", "tool_calls": [{"id": "b", "function": {"name": "read_file", "arguments": "{}"}},
                                             {"id": "c", "function": {"name": "run_shell_command", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": [{"type": "text", "text": "Wasted call — again"}]},
        {"role": "tool", "tool_call_id": "c", "content": "ok"},
    ]}))
    assert req["new_results"] == [["read_file", 19, True], ["run_shell_command", 2, False]] and req["stubs"] == 2, req
    print("qwen-proxy self-test: ok")


def serve(listen, up, log):
    lock = threading.Lock()
    t0 = time.time()

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def relay(self, body):
            t = time.time()
            rec = {"type": "req", "t": round(t - t0, 3), "path": self.path, "bytes": len(body or b"")}
            if body:
                try:
                    rec.update(request_summary(body))
                except (ValueError, AttributeError):
                    pass
            c = http.client.HTTPConnection("127.0.0.1", up, timeout=3600)
            h = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "accept-encoding")}
            c.request(self.command, self.path, body=body, headers=h)
            r = c.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            first, n, reply = None, 0, Reply()
            chat = self.path.endswith("/chat/completions")
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                if first is None:
                    first = time.time()
                n += len(chunk)
                if chat:
                    reply.feed(chunk)
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except OSError:
                    rec["client_gone"] = True
                    break
            c.close()
            end = time.time()
            rec.update(status=r.status, first_byte_s=round((first or end) - t, 3), total_s=round(end - t, 3),
                       reply_bytes=n)
            if chat:
                rec.update(reply.result())
            with lock, open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")

        def do_POST(self):
            self.relay(self.rfile.read(int(self.headers.get("Content-Length", 0))))

        def do_GET(self):
            self.relay(None)

    http.server.ThreadingHTTPServer(("127.0.0.1", listen), H).serve_forever()


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif len(sys.argv) == 4:
        serve(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(__doc__)
