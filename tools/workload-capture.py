#!/usr/bin/env python3
"""Record the chat requests Qwen Code sends, with a scripted model in place of the engine (TODO B3a).

    tools/workload-capture.py OUT_DIR SCRIPT.json [PORT]

Listens on 127.0.0.1:PORT (default 8097) as an OpenAI endpoint. Every POST to /v1/chat/completions is
written verbatim to OUT_DIR/NN-<kind>.json (kind: `main` = streaming turn with tools, `side` = anything
else: titles, next-speaker checks, JSON queries). Main turns are answered from SCRIPT.json, a list of
replies in order; each reply is {"content": "..."} or {"tool_call": {"name": ..., "arguments": {...}}},
optionally with "reasoning": "..." (streamed first as `reasoning_content`, as the engine does).
Side requests get a short plain answer (or an empty object as the forced tool's arguments).
No GPU, no model: only the client's side of the conversation is real.
"""
import json
import pathlib
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OUT = pathlib.Path(sys.argv[1])
SCRIPT = json.loads(pathlib.Path(sys.argv[2]).read_text())
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 8097
OUT.mkdir(parents=True, exist_ok=True)
state = {"n": 0, "main": 0}


def chunk(delta, finish=None):
    return {
        "id": "chatcmpl-capture",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "capture",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, v, code=200):
        b = json.dumps(v).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.send_json({"object": "list", "data": [{"id": "capture", "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            return self.send_json({"error": "not here"}, 404)
        main = bool(body.get("stream")) and bool(body.get("tools")) and body.get("tool_choice") in (None, "auto")
        state["n"] += 1
        kind = "main" if main else "side"
        path = OUT / f"{state['n']:02d}-{kind}.json"
        path.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
        print(f"{path.name}: {len(body.get('messages', []))} messages, {len(body.get('tools') or [])} tools", flush=True)
        if main:
            i = state["main"]
            state["main"] += 1
            reply = SCRIPT[i] if i < len(SCRIPT) else {"content": "Done."}
            return self.stream(reply)
        tc = body.get("tool_choice")
        if isinstance(tc, dict) or tc == "required":
            name = tc["function"]["name"] if isinstance(tc, dict) else body["tools"][0]["function"]["name"]
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_side", "type": "function", "function": {"name": name, "arguments": "{}"}}]}
            fin = "tool_calls"
        else:
            msg = {"role": "assistant", "content": "ok"}
            fin = "stop"
        if body.get("stream"):
            return self.stream({"content": msg["content"] or ""})
        self.send_json({"id": "chatcmpl-capture", "object": "chat.completion", "created": int(time.time()),
                        "model": "capture", "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                        "usage": USAGE})

    def stream(self, reply):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = []
        if reply.get("reasoning"):
            events.append(chunk({"role": "assistant", "reasoning_content": reply["reasoning"]}))
        if "tool_call" in reply:
            c = reply["tool_call"]
            events.append(chunk({"role": "assistant", "tool_calls": [{
                "index": 0, "id": f"call_{state['n']}", "type": "function",
                "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}]}))
            events.append(chunk({}, "tool_calls"))
        else:
            events.append(chunk({"role": "assistant", "content": reply["content"]}))
            events.append(chunk({}, "stop"))
        last = events[-1]
        last["usage"] = USAGE
        for e in events:
            self.wfile.write(f"data: {json.dumps(e, ensure_ascii=False)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


print(f"capturing on 127.0.0.1:{PORT} into {OUT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
