#!/usr/bin/env python3
"""TODO G3: agent traffic against a chat endpoint for a fixed time, with the card and the server sampled.

    tools/soak.py --url http://127.0.0.1:8080 --model amd-engine --minutes 120 --out DIR

One conversation at a time, as an agent client drives it: the first request of `qwen-toolcall`
(system prompt, 10 tools, a task), then per turn the model's answer goes into the history with a tool
result (or a user message when it called nothing) made of lines from `long128k.txt`, so the prompt
grows by a few thousand tokens per turn. Past --max-prompt tokens the conversation starts again (what a
compaction does to the prefix). Between turns, by a fixed schedule:
  every 4th turn   the managed-memory side request (`qwen-memory`): another system prompt, so the live
                   sequence is left and has to be parked and found again
  every 9th turn   a streamed request cut by closing the socket after 24 events; the turn is then
                   sent again and must be answered
  every 15th turn  a request with a small image (only with --images)
Standard library only. Files: `requests.jsonl` (one row per request), `samples.csv` (every 10 s: VRAM,
GTT, the server's resident memory), `summary.txt`. Exit 0 if no request failed and every cut request
was followed by an answered one; the memory criteria are read from the summary, not judged here.
"""
import argparse
import base64
import http.client
import json
import os
import random
import struct
import sys
import threading
import time
import urllib.parse
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(REPO, "bench", "workloads")


def png(width, height, rgb):
    """A plain-colour PNG, as a data URI."""
    row = b"\x00" + bytes(rgb) * width
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))
    raw = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(raw).decode()


class Card:
    """VRAM and GTT of the AMD card with the largest memory, from sysfs."""

    def __init__(self):
        best = (0, None)
        drm = "/sys/class/drm"
        for name in sorted(os.listdir(drm)) if os.path.isdir(drm) else []:
            dev = os.path.join(drm, name, "device")
            try:
                total = int(open(os.path.join(dev, "mem_info_vram_total")).read())
            except (OSError, ValueError):
                continue
            if total > best[0]:
                best = (total, dev)
        self.dev = best[1]

    def read(self, what):
        try:
            return int(open(os.path.join(self.dev, what)).read()) >> 20
        except (OSError, ValueError, TypeError):
            return -1


def server_rss(comm):
    """Resident MiB of every process whose name is `comm` (the kernel's 15-character name)."""
    total, found = 0, False
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if open(f"/proc/{pid}/comm").read().strip() != comm[:15]:
                continue
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) >> 10
                    found = True
        except OSError:
            continue
    return total if found else -1


class Soak:
    def __init__(self, a):
        self.a = a
        u = urllib.parse.urlparse(a.url)
        self.host, self.port = u.hostname, u.port or 80
        self.rng = random.Random(a.seed)
        self.t0 = time.time()
        self.end = self.t0 + a.minutes * 60
        self.rows = open(os.path.join(a.out, "requests.jsonl"), "w")
        self.card = Card()
        self.stop = threading.Event()
        self.base = json.load(open(os.path.join(WORK, "qwen-toolcall.json")))
        self.memory = json.load(open(os.path.join(WORK, "qwen-memory.json")))
        self.filler = open(os.path.join(WORK, "long128k.txt"), errors="replace").read().split("\n")
        self.count = {"turn": 0, "memory": 0, "cancel": 0, "image": 0, "failed": 0, "restart": 0,
                      "recovered": 0}
        self.rates = []
        self.streak = 0

    # one request -------------------------------------------------------------------------------

    def body(self, src, messages, n):
        b = {k: v for k, v in src.items() if k in ("tools", "chat_template_kwargs", "reasoning_effort")}
        b.update(model=self.a.model, messages=messages, max_tokens=n, temperature=1.0, top_p=0.95,
                 top_k=20, seed=self.rng.randrange(1, 1 << 30), cache_prompt=True)
        return b

    def log(self, kind, wall, status, reply=None, error=None, **more):
        t = (reply or {}).get("timings") or {}
        u = (reply or {}).get("usage") or {}
        row = {"t": round(time.time() - self.t0, 1), "kind": kind, "status": status,
               "wall_s": round(wall, 2), "prompt_tokens": u.get("prompt_tokens"),
               "cache_n": t.get("cache_n"), "prompt_n": t.get("prompt_n"),
               "predicted_n": t.get("predicted_n"),
               "predicted_per_second": t.get("predicted_per_second"),
               "prompt_per_second": t.get("prompt_per_second")}
        if error:
            row["error"] = error[:400]
        row.update(more)
        self.rows.write(json.dumps(row) + "\n")
        self.rows.flush()
        ok = status == 200
        self.streak = 0 if ok or kind == "cancel" else self.streak + 1
        if not ok and kind != "cancel":
            self.count["failed"] += 1
        if ok and kind == "turn" and (t.get("predicted_n") or 0) >= 64 and t.get("predicted_per_second"):
            self.rates.append((row["t"], t["predicted_per_second"]))
        return row

    def post(self, kind, body, **more):
        """A whole (unstreamed) request. Returns the reply or None."""
        t = time.time()
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=self.a.timeout)
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            text = r.read().decode(errors="replace")
            c.close()
            reply = json.loads(text) if r.status == 200 else None
            self.log(kind, time.time() - t, r.status, reply, None if reply else text, **more)
            return reply
        except (OSError, ValueError, http.client.HTTPException) as e:
            self.log(kind, time.time() - t, 0, error=repr(e), **more)
            return None

    def cut(self, body):
        """A streamed request, dropped by closing the socket after 24 events."""
        t = time.time()
        events = 0
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=self.a.timeout)
            c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            status = r.status
            while status == 200 and events < 24:
                line = r.fp.readline()
                if not line:
                    break
                events += line.startswith(b"data:")
            c.sock.close() if c.sock else None
            c.close()
        except (OSError, http.client.HTTPException) as e:
            self.log("cancel", time.time() - t, 0, error=repr(e), events=events)
            return
        self.log("cancel", time.time() - t, status, events=events)

    # the conversation --------------------------------------------------------------------------

    def chunk(self):
        n = self.rng.randrange(60, 320)
        at = self.rng.randrange(0, max(1, len(self.filler) - n))
        return "\n".join(self.filler[at:at + n])

    def extend(self, messages, reply):
        m = reply["choices"][0]["message"]
        keep = {"role": "assistant", "content": m.get("content") or ""}
        for k in ("reasoning_content", "tool_calls"):
            if m.get(k):
                keep[k] = m[k]
        messages.append(keep)
        calls = m.get("tool_calls") or []
        for call in calls:
            messages.append({"role": "tool", "tool_call_id": call.get("id", "call_0"),
                             "content": "Output:\n" + self.chunk()})
        if not calls:
            messages.append({"role": "user", "content":
                             "Go on with the task. This is the next file to consider:\n" + self.chunk()})

    def run(self):
        messages = list(self.base["messages"])
        turn = 0
        while time.time() < self.end and not self.stop.is_set():
            if self.streak >= 5:
                print("5 requests in a row failed: stopping", file=sys.stderr)
                return False
            turn += 1
            body = self.body(self.base, messages, self.a.tokens)
            if turn % 9 == 0:
                self.count["cancel"] += 1
                self.cut(body)
            reply = self.post("turn", body, after_cancel=turn % 9 == 0, messages=len(messages))
            if reply is None:
                time.sleep(5)
                messages = list(self.base["messages"])
                self.count["restart"] += 1
                continue
            self.count["turn"] += 1
            self.count["recovered"] += turn % 9 == 0
            self.extend(messages, reply)
            if turn % 4 == 0:
                self.count["memory"] += 1
                self.post("memory", self.body(self.memory, self.memory["messages"], 64))
            if self.a.images and turn % 15 == 0:
                self.count["image"] += 1
                colour = self.rng.choice([(200, 30, 30), (30, 160, 60), (40, 60, 200)])
                content = [{"type": "image_url", "image_url": {"url": png(224, 224, colour)}},
                           {"type": "text", "text": "Which colour fills this image? One word."}]
                self.post("image", self.body({}, [{"role": "user", "content": content}], 48))
            if (reply.get("usage") or {}).get("prompt_tokens", 0) > self.a.max_prompt:
                messages = list(self.base["messages"])
                self.count["restart"] += 1
        return True

    # sampling and the summary ------------------------------------------------------------------

    def sample(self):
        with open(os.path.join(self.a.out, "samples.csv"), "w") as f:
            f.write("t,vram_mib,gtt_mib,server_rss_mib\n")
            while not self.stop.wait(10):
                f.write(f"{time.time() - self.t0:.0f},{self.card.read('mem_info_vram_used')},"
                        f"{self.card.read('mem_info_gtt_used')},{server_rss(self.a.process)}\n")
                f.flush()

    def summary(self, finished):
        rows = [line.split(",") for line in open(os.path.join(self.a.out, "samples.csv")).read().split("\n")[1:] if line]
        out = [f"minutes {((time.time() - self.t0) / 60):.1f} of {self.a.minutes}, ran to the end: {finished}",
               "requests: " + ", ".join(f"{k} {v}" for k, v in self.count.items())]
        for i, name in ((1, "VRAM"), (2, "GTT"), (3, "server resident")):
            v = [int(r[i]) for r in rows if int(r[i]) >= 0]
            if not v:
                out.append(f"{name}: no samples")
                continue
            peak = max(v)
            steady = [x for x in v if x > peak - 1024]
            out.append(f"{name} MiB: first {v[0]}, last {v[-1]}, min {min(v)}, max {peak}"
                       + (f"; while loaded (within 1 GiB of the peak): {min(steady)} … {max(steady)},"
                          f" spread {max(steady) - min(steady)}" if name == "VRAM" else ""))
        if len(self.rates) >= 8:
            q = len(self.rates) // 4
            first = sorted(r for _, r in self.rates[:q])[q // 2]
            last = sorted(r for _, r in self.rates[-q:])[q // 2]
            out.append(f"decode tok/s, median of the first / last quarter of {len(self.rates)} turns: "
                       f"{first:.1f} / {last:.1f}")
        cancels_ok = self.count["recovered"] == self.count["cancel"]
        out.append(f"cut requests answered afterwards: {self.count['recovered']} of {self.count['cancel']}")
        text = "\n".join(out)
        open(os.path.join(self.a.out, "summary.txt"), "w").write(text + "\n")
        print(text)
        return finished and self.count["failed"] == 0 and cancels_ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--model", default="amd-engine")
    p.add_argument("--minutes", type=float, default=120)
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", type=int, default=1024, help="max_tokens of a turn")
    p.add_argument("--max-prompt", type=int, default=200000, help="start the conversation again past this")
    p.add_argument("--images", action="store_true")
    p.add_argument("--process", default="amd-engine-server", help="server process name for the RSS column")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = Soak(a)
    sampler = threading.Thread(target=s.sample, daemon=True)
    sampler.start()
    try:
        finished = s.run()
    except KeyboardInterrupt:
        finished = False
    s.stop.set()
    sampler.join(timeout=15)
    sys.exit(0 if s.summary(finished) else 1)


if __name__ == "__main__":
    main()
