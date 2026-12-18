"""Block G of `agent-replay.py` (TODO MA1): several scripted agent sessions against one server at once."""
import json
import random
import sys
import threading
import time


def agent(self, start, TURNS):
    """One agent of block G; `start` = the barrier all agents leave together."""
    a, i = self.a, self.agent
    if i:
        # its own task line behind the session's task, its own part of the text, its own turn sizes
        task = self.base["messages"][1]
        parts = list(task["content"]) + [{"type": "text", "text": f"Work stream {i}: start in src/part{i}."}]
        self.messages = [self.base["messages"][0], {"role": "user", "content": parts}]
        at = len(self.growth.text) * i // a.agents
        self.growth.at = self.growth.text.index("\n", at) + 1
    pause = random.Random(a.seed * 31 + i)
    start.wait()
    prev = None
    for k in range(a.turns + 1):
        if k:
            self.turn += 1
            sizes = TURNS[(self.turn - 1 + 7 * i) % len(TURNS)]
            self.messages += self.turn_messages(sizes, self.growth)
        row = self.send("agent", self.messages, n=a.gen, prev_prompt=prev)
        prev = row.get("prompt_tokens") or row.get("prompt_tokens_rendered")
        if a.pause and k < a.turns:
            time.sleep(pause.uniform(*a.pause))


def spread(v):
    """(median, p95) by linear interpolation; (None, None) without values."""
    v = sorted(v)
    if not v:
        return None, None

    def q(f):
        h = (len(v) - 1) * f
        lo = int(h)
        return round(v[lo] + (h - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo]), 1)
    return q(0.5), q(0.95)


def run(a, Session, TURNS):
    """Block G: the agents on threads, then the summary. Returns the exit status."""
    rows, lock = open(a.out, "w"), threading.Lock()
    sessions = [Session(a, agent=i, rows=rows, lock=lock) for i in range(a.agents)]
    start = threading.Barrier(a.agents + 1)
    errors = []

    def work(s):
        try:
            agent(s, start, TURNS)
        except Exception as e:  # noqa: BLE001 - reported, the other agents go on
            errors.append(f"agent {s.agent}: {e}")
            start.abort()

    threads = [threading.Thread(target=work, args=(s,)) for s in sessions]
    for t in threads:
        t.start()
    try:
        start.wait()
    except threading.BrokenBarrierError:
        pass
    t0 = time.monotonic()
    for s in sessions:
        s.t0 = time.time()
    for t in threads:
        t.join()
    makespan = time.monotonic() - t0
    rows.close()
    if a.dry:
        print(f"block G: {a.agents} agents rendered, {len(errors)} errors", file=sys.stderr)
        return 1 if errors else 0
    done = [json.loads(line) for line in open(a.out)]
    ok = [r for r in done if r.get("status") == 200 and r.get("timings")]
    per = []
    for i in range(a.agents):
        mine = [r for r in ok if r["agent"] == i]
        t = [r["timings"] for r in mine]
        ttft, ttft95 = spread([r["client_first_ms"] for r in mine])
        qm, q95 = spread([x.get("queue_ms", 0) for x in t])
        tot, tot95 = spread([r["client_total_ms"] for r in mine])
        per.append({
            "agent": i, "requests": len(mine), "prompt_tokens_end": mine[-1]["prompt_tokens"] if mine else None,
            "ttft_ms_p50": ttft, "ttft_ms_p95": ttft95, "queue_ms_p50": qm, "queue_ms_p95": q95,
            "queue_s_sum": round(sum(x.get("queue_ms", 0) for x in t) / 1e3, 2),
            "turn_ms_p50": tot, "turn_ms_p95": tot95,
            "busy_s": round(sum(x.get("total_ms", 0) for x in t) / 1e3, 2),
            "predicted_n": sum(x.get("predicted_n", 0) for x in t),
            "predicted_s": round(sum(x.get("predicted_ms", 0) for x in t) / 1e3, 2),
            "prompt_n": sum(x.get("prompt_n", 0) for x in t),
            "prompt_s": round(sum(x.get("prompt_ms", 0) for x in t) / 1e3, 2),
            # tokens decoded again although the engine had read them for this agent's last request
            "reread_n": sum(max(0, r["prev_prompt"] - x.get("cache_n", 0)) for r, x in zip(mine, t) if r.get("prev_prompt")),
            "parked": sum(bool(x.get("parked")) for x in t), "unparked": sum(bool(x.get("unparked")) for x in t),
            "swap_s": round(sum(x.get("swap_ms", 0) for x in t) / 1e3, 2),
            "pre_resume_s": round(sum((x.get("pre_ms") or {}).get("resume", 0) for x in t) / 1e3, 2),
            "resume": {k: sum(x.get("resume") == k for x in t) for k in sorted({str(x.get("resume")) for x in t})},
        })
    gen = sum(x["predicted_n"] for x in per)
    summary = {"agents": a.agents, "turns": a.turns, "gen": a.gen, "pause": a.pause, "seed": a.seed,
               "makespan_s": round(makespan, 2), "requests": len(ok), "errors": errors,
               "busy_s": round(sum(x["busy_s"] for x in per), 2), "predicted_n": gen,
               "predicted_per_makespan_s": round(gen / makespan, 1), "per_agent": per}
    json.dump(summary, open(a.out + ".summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), file=sys.stderr)
    return 1 if errors or len(ok) != a.agents * (a.turns + 1) else 0
