#!/usr/bin/env python3
"""Image requests against an OpenAI-compatible endpoint (TODO V8): one JSON line per request with the
server's timings and the start of the answer.

  ask.py --url http://127.0.0.1:18090 --image FILE.png [--model NAME] [--max-tokens 96] [--repeat 2]
         [--follow-up "question"]
The request is repeated `--repeat` times unchanged (the second shows what the server kept), then, with
`--follow-up`, sent once more with the answer and a second question appended.
"""
import argparse
import base64
import json
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--model", default="amd-engine")
ap.add_argument("--question", default="Describe this image in two sentences. What shapes, colours and text do you see?")
ap.add_argument("--max-tokens", type=int, default=96)
ap.add_argument("--repeat", type=int, default=2)
ap.add_argument("--follow-up")
ap.add_argument("--label", default="")
a = ap.parse_args()

uri = "data:image/png;base64," + base64.b64encode(open(a.image, "rb").read()).decode()
messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                         {"type": "text", "text": a.question}]}]


def ask(messages, what):
    body = {"model": a.model, "messages": messages, "max_tokens": a.max_tokens, "temperature": 0, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        print(json.dumps({"label": a.label, "image": a.image, "what": what, "error": e.read().decode()[:400]}))
        return None
    wall = time.time() - t
    m = r["choices"][0]["message"]
    tm = r.get("timings", {})
    keep = ["cache_n", "prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_per_second",
            "image_n", "image_encoded_n", "image_ms", "ttft_ms", "total_ms", "load_ms"]
    print(json.dumps({"label": a.label, "image": a.image.split("/")[-1], "what": what, "wall_ms": round(wall * 1e3, 1),
                      "usage": r.get("usage"), **{k: tm[k] for k in keep if k in tm},
                      "answer": (m.get("content") or "")[:400]}), flush=True)
    return m.get("content") or ""


answer = None
for i in range(a.repeat):
    answer = ask(messages, "first" if i == 0 else "again")
    if answer is None:
        sys.exit(1)
if a.follow_up:
    ask(messages + [{"role": "assistant", "content": answer}, {"role": "user", "content": a.follow_up}], "follow-up")
