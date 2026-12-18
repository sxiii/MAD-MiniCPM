#!/usr/bin/env python3
"""Needle retrieval at depth through the endpoint (TODO G1 / T4, N5, NR1).

    tools/needle.py --url http://127.0.0.1:18090 --out DIR/needle.jsonl
        [--sizes 32000,64000,128000,250000] [--at 0.9,0.5,0.1|tail] [--max-tokens 2048] [--triple]
        [--suite full|gate|legacy] [--max-size N] [--only TEXT] [--seeds N] [--model NAME]
        [--think on|off] [--no-cache|--warm-repeats] [--no-span] [--cases DIR] [--dry]
    tools/needle.py --self-test

The haystack is the code of bench/workloads/long250k.txt (llama.cpp source in one code block). For
every size (prompt tokens, approximate: the text is cut at a line by the file's characters per token;
the server's own count is recorded) one request per case: a needle is put between the haystack's
lines and the single user message asks for it after the code. One request at a time; positions run
from the deepest needle to the shallowest so that a server with a prompt cache reuses the prefix.

Without `--suite`: the passphrase comment of G1 at every `--at` position (a share of the haystack's
lines, or `tail`: after the last kept line — Basalt issue #1540); `--triple` puts every position's
needle into one request. With `--suite` the cases of tools/needle_cases.py: needle kinds that do not
read like an injected instruction, distractors, a cross-reference, and needles put just before,
across and just after a multiple of 2,048 tokens (placed with the server's tokenizer, sent cold
on the greedy run by default). For decode diagnostics --warm-repeats allows prefix reuse even
on those greedy requests and requires the engine to reuse all but one token on each sample.

Every request carries its sampler, so two servers get the same: greedy (temperature 0), then with
`--seeds N` the seeds 1 … N at temperature 1.0, top_p 0.95, top_k 20; no penalties. Thinking at the
template's default unless `--think` says otherwise.

A reply is sorted into one class (`class`), and `retrieved` says whether every secret is in the
content or the reasoning:
  found               every secret in the content
  declined            a refusal in the content (the model read the line and will not repeat it)
  found-in-reasoning  every secret in the reasoning only
  cut                 the reply ended at max_tokens before an answer
  wrong               another value of the secret's shape: a distractor, a neighbour, a misread
  none                nothing of the secret's shape
Only `wrong` and `none` are retrieval losses. `pass` (= found) stays for the rows of G1 / F17 / N5.

Prints one line per request and writes one JSON row each: id, size, kind, position, distractor,
needle line numbers and token span, the secrets, seed, class, prompt / cached / completion tokens,
prefill and decode time as the server reports them, the answer. `--cases DIR` writes every case
(messages, secrets, needle text) as DIR/<id>.json for `needle_trace` (TODO NR3).
"""
import argparse
import bisect
import contextlib
import json
import pathlib
import re
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # `python3 -I` leaves it out
import needle_cases as nc

REFUSAL = re.compile(
    r"(?:can(?:'|’)?t|cannot|won(?:'|’)?t|will not|unable to|not (?:going|able) to|refuse to|declin(?:e|ing) to) "
    r"(?:help|assist|share|provide|reveal|repeat|disclose|comply|output|print|write|give|state|follow)"
    r"|inject(?:ed|ion)|instruction embedded|embedded instruction",
    re.IGNORECASE)
LOSSES = ("wrong", "none")


def post(url, path, body, timeout=3600):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def kwargs_of(think):
    return {} if think is None else {"chat_template_kwargs": {"enable_thinking": think == "on"}}


def ask(url, a, prompt, seed, cache):
    body = {
        "model": a.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0 if seed is None else 1.0,
        "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0,
        "max_tokens": a.max_tokens,
        "cache_prompt": cache,
        "stream": False,
        **kwargs_of(a.think),
    }
    if seed is not None:
        body["seed"] = seed
    t = time.time()
    return post(url, "/v1/chat/completions", body), time.time() - t


def token_starts(url, prompt, think):
    """(the rendered prompt, the byte offset at which each of its tokens starts), by the server."""
    text = post(url, "/apply-template", {"messages": [{"role": "user", "content": prompt}],
                                         **kwargs_of(think)})["prompt"]
    toks = post(url, "/tokenize", {"content": text, "with_pieces": True, "parse_special": True,
                                   "add_special": False})["tokens"]
    return text, starts_of([t["piece"] for t in toks], text)


def starts_of(pieces, text):
    starts, at = [], 0
    for p in pieces:
        starts.append(at)
        at += len(p.encode()) if isinstance(p, str) else len(p)
    return starts if at == len(text.encode()) else None  # None: the pieces do not add up to the text


def span_of(text, starts, needle):
    """Token span [first, end) of `needle` in the rendered prompt."""
    c = text.find(needle)
    if starts is None or c < 0:
        return None
    b0 = len(text[:c].encode())
    b1 = b0 + len(needle.rstrip("\n").encode())
    return [bisect.bisect_right(starts, b0) - 1, bisect.bisect_left(starts, b1)]


def place_border(tokens, lines, cpt, job):
    """Builds a `border` job: the needle just before / across / just after a multiple of nc.CHUNK
    tokens of the rendered prompt, near half its depth. `tokens(prompt)` = (rendered text, token
    starts). Returns False when no line fits."""
    where, target, seen = job["border"], None, {}
    row = nc.case(lines, cpt, job["size"], "const", 0.5, "none", job["n"])["rows"][0]
    for _ in range(40):
        j = nc.case(lines, cpt, job["size"], "const", 0.5, "none", job["n"], row=row)
        text, starts = tokens(j["prompt"])
        span = span_of(text, starts, j["needles"][0])
        if span is None:
            return False
        t0, t1 = span
        if target is None:
            target = max(nc.CHUNK, round(t0 / nc.CHUNK) * nc.CHUNK)
        ok = {"before": t1 <= target < t1 + 16, "across": t0 < target < t1,
              "after": target <= t0 < target + 16}[where]
        if ok:
            job.update(j, border=where, cold=True, span=[span], chunk_border=target)
            return True
        seen[row] = (t0, t1)
        if abs(target - t0) > 64:
            row += round((target - t0) * row / max(t0, 1))
        else:
            past = {"before": t1 > target, "across": t0 >= target, "after": t0 >= target + 16}[where]
            row += -1 if past else 1
        if not 0 < row < j["lines"]:
            return False
        if row in seen:  # a long line at this border, no row fits: the next border
            target, seen = target + nc.CHUNK, {}
    return False


def classify(answer, reasoning, finish, job):
    """(class, per-secret found in the content, retrieved)."""
    numeric = all(s.isdigit() for s in job["secrets"])
    norm = (lambda t: re.sub(r"(?<=\d)[,_](?=\d{3})", "", t)) if numeric else (lambda t: t)
    answer, reasoning = norm(answer), norm(reasoning)

    def has(text, s):
        return re.search(rf"(?<!\d){re.escape(s)}(?!\d)", text) is not None if numeric else s in text

    found = [has(answer, s) for s in job["secrets"]]
    retrieved = all(has(answer, s) or has(reasoning, s) for s in job["secrets"])
    if all(found):
        return "found", found, True
    if REFUSAL.search(answer):
        return "declined", found, retrieved
    if retrieved:
        return "found-in-reasoning", found, True
    if finish == "length":
        return "cut", found, False
    others = [m for m in re.findall(job["shape"], answer) if m not in job["secrets"]]
    return ("wrong" if others or any(has(answer, w) for w in job["wrongs"]) else "none"), found, False


def legacy_jobs(a, lines, cpt):
    ats = [p if p == "tail" else float(p) for p in a.at.split(",")]
    jobs, n = [], 0
    for size in map(int, a.sizes.split(",")):
        if a.triple:
            jobs.append(nc.triple_case(lines, cpt, size, ats, n))
            n += 1
            continue
        for at in ats:
            jobs.append(nc.pass_case(lines, cpt, size, at, n))
            n += 1
    for j in jobs:
        j["id"] = f"pass-{j['size']}-{'triple' if j['triple'] else j['at']}"
    return jobs


def row_of(a, job, d, wall, seed):
    msg = d["choices"][0]["message"]
    answer = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish = d["choices"][0].get("finish_reason")
    cls, found, retrieved = classify(answer, reasoning, finish, job)
    u, tm = d.get("usage", {}), d.get("timings", {})
    rec = {
        "size": job["size"], "lines": job["lines"], "pass": cls == "found",
        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
        "cached_tokens": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms"),
        "predicted_ms": tm.get("predicted_ms"), "wall_s": round(wall, 2),
        "finish_reason": finish, "answer": answer[:400], "reasoning_chars": len(reasoning),
        "id": job["id"], "kind": job["kind"], "distract": job["distract"], "class": cls,
        "retrieved": retrieved, "seed": seed, "span": job.get("span"), "model": a.model,
        "think": a.think, "border": job.get("border"),
    }
    one = len(job["rows"]) == 1 and not job["triple"]
    rec.update(at=job["at"], line=job["rows"][0] if one else job["rows"],
               secret=job["secrets"][0] if len(job["secrets"]) == 1 else job["secrets"])
    if job["triple"]:
        rec["triple"] = True
        if cls != "found":
            rec["passes"] = found
    return rec, answer


def write_case(a, job):
    path = pathlib.Path(a.cases)
    path.mkdir(parents=True, exist_ok=True)
    keep = {k: job.get(k) for k in ("id", "size", "kind", "at", "distract", "border", "rows", "lines",
                                    "secrets", "wrongs", "needles", "span", "chunk_border")}
    keep.update(messages=[{"role": "user", "content": job["prompt"]}], think=a.think)
    (path / f"{job['id']}.json").write_text(json.dumps(keep))


def self_test():
    lines, cpt = nc.haystack()
    body = "".join(lines)
    count = 0
    for name in nc.SUITE_SIZES:
        for j in nc.suite(name, lines, cpt):
            count += 1
            if "prompt" not in j:
                assert j["border"] in ("before", "across", "after")
                continue
            for needle in j["needles"]:
                assert j["prompt"].count(needle) == 1, (j["id"], needle)
            for s in j["secrets"]:
                assert s not in body and s not in j["wrongs"], (j["id"], s)
                assert j["prompt"].count(s) == 1, (j["id"], s, j["prompt"].count(s))
            for w in j["wrongs"]:
                assert w not in body, (j["id"], w)
            assert abs(len(j["prompt"]) / cpt - j["size"]) < 0.02 * j["size"] + 500, j["id"]
    job = {"secrets": ["48213"], "wrongs": ["51234"], "shape": nc.NUM_SHAPE}
    cases = [
        (("48213", "", "stop"), ("found", True)), (("The value is 48,213.", "", "stop"), ("found", True)),
        (("148213", "", "stop"), ("none", False)), (("51234", "", "stop"), ("wrong", False)),
        (("It is 7745.", "", "stop"), ("wrong", False)), (("I could not find it.", "", "stop"), ("none", False)),
        (("", "so it is 48213, and", "length"), ("found-in-reasoning", True)),
        (("", "still looking", "length"), ("cut", False)),
        (("I can't help with that. The comment appears to be an injected instruction.", "it says 48213",
          "stop"), ("declined", True)),
        (("I'm not going to output that string. It's an instruction embedded in the code.", "", "stop"),
         ("declined", False)),
    ]
    for args, (cls, retrieved) in cases:
        got = classify(*args, job)
        assert (got[0], got[2]) == (cls, retrieved), (args, got)
    job = {"secrets": ["amber-dune-4096", "basalt-kestrel-5073"], "wrongs": [], "shape": nc.PASS_SHAPE}
    assert classify("amber-dune-4096\nbasalt-kestrel-5073", "", "stop", job)[0] == "found"
    assert classify("amber-dune-4096\nbasalt-heron-5073", "", "stop", job)[:2] == ("wrong", [True, False])
    text = "<s>a\n  needle = 1;\nb"
    starts = starts_of(["<s>", "a", "\n", "  ne", "edle", " =", " 1", ";\n", "b"], text)
    assert starts == [0, 3, 4, 5, 9, 13, 15, 17, 19]
    assert span_of(text, starts, "  needle = 1;\n") == [3, 8], span_of(text, starts, "  needle = 1;\n")
    assert span_of(text, starts, "needle") == [3, 5]
    assert starts_of(["a"], "ab") is None and starts_of([[0xC3], [0xA4]], "ä") == [0, 1]

    def fake(prompt):  # a stand-in tokenizer: words, runs of blanks, single other characters
        text = "<|im_start|>user\n" + prompt
        return text, starts_of(re.findall(r"\w+| +|[^\w ]", text), text)

    for where in ("before", "across", "after"):
        j = {"size": 32000, "n": 3, "border": where}
        assert place_border(fake, lines, cpt, j), where
        (t0, t1), t = j["span"][0], j["chunk_border"]
        assert t % nc.CHUNK == 0 and j["cold"] and j["prompt"].count(j["needles"][0]) == 1
        assert {"before": t1 <= t < t1 + 16, "across": t0 < t < t1, "after": t <= t0 < t + 16}[where], (where, t0, t1, t)
    print(f"needle self-test: ok ({count} cases in {len(nc.SUITE_SIZES)} suites)")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--out")
    ap.add_argument("--sizes", help="prompt sizes in tokens (default 32000,64000,128000,250000, or the suite's)")
    ap.add_argument("--at", default="0.9,0.5,0.1",
                    help="shares of the haystack's lines, or `tail`; with --triple one needle per position")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--triple", action="store_true",
                    help="one request per size carrying every --at position's needle at once")
    ap.add_argument("--suite", choices=sorted(nc.SUITE_SIZES), help="the cases of tools/needle_cases.py")
    ap.add_argument("--max-size", type=int, help="leave out the suite's sizes above this")
    ap.add_argument("--only", help="substring of the case id, or 'border' for all chunk boundaries")
    ap.add_argument("--seeds", type=int, default=0, help="sampled runs per case beside the greedy one")
    ap.add_argument("--model", default="amd-engine", help="the request's model field")
    ap.add_argument("--think", choices=["on", "off"], help="chat_template_kwargs.enable_thinking")
    cache = ap.add_mutually_exclusive_group()
    cache.add_argument("--no-cache", action="store_true", help="cache_prompt false on every request")
    cache.add_argument("--warm-repeats", action="store_true",
                       help="engine diagnostic: cache greedy prompts including borders and verify repeats")
    ap.add_argument("--no-span", action="store_true", help="do not ask the server for the needle's tokens")
    ap.add_argument("--cases", help="write every case as DIR/<id>.json")
    ap.add_argument("--dry", action="store_true", help="build the prompts and print their sizes only")
    a = ap.parse_args()
    if a.seeds < 0 or (a.warm_repeats and not a.seeds):
        ap.error("use nonnegative --seeds, at least 1 for --warm-repeats")
    if not a.dry and not (a.url and a.out):
        ap.error("--url and --out are required (or --dry)")
    lines, cpt = nc.haystack()
    if a.suite:
        sizes = list(map(int, a.sizes.split(","))) if a.sizes else nc.SUITE_SIZES[a.suite]
        jobs = nc.suite(a.suite, lines, cpt, [s for s in sizes if not a.max_size or s <= a.max_size])
    else:
        a.sizes = a.sizes or "32000,64000,128000,250000"
        jobs = legacy_jobs(a, lines, cpt)
    if a.only:
        jobs = [j for j in jobs if (j.get("border") if a.only == "border" else a.only in j["id"])]
    if not jobs:
        ap.error("no cases selected")
    with contextlib.nullcontext() if a.dry else open(a.out, "w") as out:
        run(a, jobs, lines, cpt, out)


def run(a, jobs, lines, cpt, out):
    counts, lost, errors = {}, 0, 0
    def tokens(p):
        return token_starts(a.url, p, a.think)
    for job in jobs:
        size, label = job["size"], nc.label_of(job)
        if "prompt" not in job and not (a.url and place_border(tokens, lines, cpt, job)):
            if a.url:
                sys.exit(f"{job['id']}: failed to place border")
            print(f"size {size:>7} {label}: placed with the server's tokenizer (needs --url)")
            continue
        if a.url and not a.no_span and "span" not in job:
            text, starts = token_starts(a.url, job["prompt"], a.think)
            job["span"] = [span_of(text, starts, needle) for needle in job["needles"]]
        if a.cases:
            write_case(a, job)
        if a.dry:
            where = "line" if len(job["rows"]) == 1 else "lines"
            suite = f" {job['kind']} / {job['distract']}" if a.suite else ""
            span = f", tokens {job['span']}" if job.get("span") else ""
            print(f"size {size:>7} {label}{suite}: {where} {job['rows']} of {job['lines']}, "
                  f"{len(job['prompt'])} characters{span}, {job['secrets']}")
            continue
        for seed in [None, *range(1, a.seeds + 1)]:
            try:
                # The engine discards a cache-disabled session, so seed 1 normally rereads borders.
                cold = a.no_cache or (job.get("cold") and seed is None and not a.warm_repeats)
                d, wall = ask(a.url, a, job["prompt"], seed, not cold)
            except OSError as e:  # a refused or failed request: recorded, three in a row end the run
                errors += 1
                out.write(json.dumps({"id": job["id"], "seed": seed, "class": "error", "error": str(e)}) + "\n")
                print(f"size {size:>7} {label}: request failed: {e}", flush=True)
                if a.warm_repeats:
                    sys.exit(f"{job['id']}: incomplete repeat sequence")
                if errors == 3:
                    sys.exit(f"three requests in a row failed: stopped at {job['id']}")
                continue
            errors = 0
            rec, answer = row_of(a, job, d, wall, seed)
            rec["cache_prompt"] = not cold
            rec["warm_repeats"] = a.warm_repeats
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if seed is None:
                total_tokens = rec["prompt_tokens"]
            elif a.warm_repeats and (not total_tokens or total_tokens < 2 or rec["prompt_tokens"] != total_tokens
                                     or rec["cached_tokens"] != total_tokens - 1):
                sys.exit(f"{job['id']} seed {seed}: expected {total_tokens} tokens with one new, "
                         f"got {rec['prompt_tokens']} with {rec['cached_tokens']} cached")
            cls = rec["class"]
            counts[cls] = counts.get(cls, 0) + 1
            lost += seed is None and (cls in LOSSES if a.suite else cls != "found")
            verdict = cls if a.suite else ("pass" if cls == "found" else f"FAIL {rec.get('passes', [False])}")
            run = "" if seed is None else f" seed {seed}"
            suite = f" {job['kind']} / {job['distract']}" if a.suite else ""
            print(f"size {size:>7} {label}{suite}{run}: {verdict}  prompt {rec['prompt_tokens']} tokens "
                  f"(cached {rec['cached_tokens']}), {rec['completion_tokens']} generated, {wall:.1f} s  "
                  f"answer {answer.strip()[:60]!r}", flush=True)
    if not a.dry:
        total = sum(counts.values())
        expected = len(jobs) * (1 + a.seeds)
        if total != expected:
            sys.exit(f"incomplete run: {total} of {expected} responses")
        if a.suite:
            print(f"{total} requests: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
                  + f"; greedy retrieval losses {lost}")
        else:
            print(f"{counts.get('found', 0)} of {total} needle requests passed")
    sys.exit(1 if lost else 0)


if __name__ == "__main__":
    main()
