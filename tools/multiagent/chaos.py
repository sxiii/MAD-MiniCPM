"""Drive real SSE disconnects, saturation, retries and simultaneous generation on loopback."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier

from client import Client, check, report

PROMPTS = (
    "List every integer from 1 to 900 in order, writing each one explicitly.",
    "Write out all integers from 901 to 1800 in order. Never skip a number.",
)


def delta(r):
    """Wait for generated text, not the initial empty assistant role."""
    check(
        r.status == 200 and r.getheader("Content-Type").startswith("text/event-stream"),
        r.status,
    )
    for line in r:
        if not line.startswith(b"data: "):
            continue
        chunk = json.loads(line[6:])
        check("error" not in chunk, chunk)
        choice = chunk["choices"][0]
        check(choice["finish_reason"] is None, "stream ended before cancellation")
        d = choice["delta"]
        if d.get("content") or d.get("reasoning_content"):
            return
    raise AssertionError("stream closed before text")


def burst(c, pool):
    """Keep both seats generating until the other six permits are held by queued streams."""
    before = c.drained()
    gate = Barrier(12, timeout=15)

    def contender(i):
        gate.wait()
        with c.request(f"queued request {i}", stream=True) as r:
            if r.status == 503:
                check(
                    "request queue full" in json.load(r)["error"]["message"],
                    "unexpected 503",
                )
            else:
                check(
                    r.status == 200
                    and r.getheader("Content-Type").startswith("text/event-stream"),
                    "unexpected admission result",
                    r.status,
                )
            return r.status

    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                c.request(p, 2048, stream=True, thinking_budget_tokens=1)
            )
            for p in PROMPTS
        ]
        for r in streams:
            delta(r)
        check(c.metrics()["requests_pending"] == 2, "both streams must be running")
        statuses = list(pool.map(contender, range(gate.parties)))
        # Queued clients disconnect after headers. The worker still owns their permits.
        check(statuses.count(200) == 6 and statuses.count(503) == 6, statuses)
        check(
            c.get("/health")["loaded"] and c.get("/slots")[0]["is_processing"],
            "lost health",
        )
        check(c.metrics()["requests_pending"] == 8, "admission changed during burst")
        # Close both active streams together.
    start = time.monotonic()
    after = c.drained()
    generated = after["tokens_predicted_total"] - before["tokens_predicted_total"]
    check(after["requests_total"] - before["requests_total"] == 8, before, after)
    check(
        after["requests_disconnected_total"] - before["requests_disconnected_total"]
        == 8,
        "missed disconnects",
        after,
    )
    check(0 < generated < 4096, "streams ran to the limit", generated)
    report(
        case="burst",
        admitted=8,
        busy=6,
        generated=generated,
        drain_s=time.monotonic() - start,
    )


def retry(c, pool, controls, n):
    def one(i):
        t, answer = c.chat(PROMPTS[i], n, thinking_budget_tokens=1)
        check(answer == controls[i], "retry differs from cold control", i)
        return t["seq"]

    seats = list(pool.map(one, range(2)))
    check(set(seats) == {0, 1}, "missing second resident", seats)
    c.drained()


def prefill_cut(c):
    before = c.drained()
    # The server sends headers after 3s while a long prompt is still being processed.
    with c.request(" cold" * 55000, 256, stream=True) as r:
        check(r.status == 200, r.status)
        check(c.metrics()["requests_pending"] == 1, "prefill already completed")
    after = c.drained()
    generated = after["tokens_predicted_total"] - before["tokens_predicted_total"]
    check(generated == 0, "client disconnected too late for prefill test", generated)
    read = after["prompt_tokens_total"] - before["prompt_tokens_total"]
    check(0 < read < 55022, "did not count partial work", read)
    check(
        after["requests_disconnected_total"] - before["requests_disconnected_total"]
        == 1,
        after,
    )
    resumed, _ = c.chat(" cold" * 55000)
    check(resumed["cache_n"] == read, "retry lost the partial prompt", read, resumed)
    check(resumed["prompt_n"] + read == 55022, "retry length changed", resumed)
    report(
        case="prefill-cut", generated=generated, decoded=read, reused=resumed["cache_n"]
    )


def survivor(c, pool, expected):
    with c.request(PROMPTS[1], 2048, stream=True) as r:
        delta(r)
        survivor = pool.submit(c.chat, PROMPTS[0], 96, thinking_budget_tokens=1)
        end = time.monotonic() + 5
        while c.metrics()["requests_pending"] != 2:
            check(time.monotonic() < end, "no concurrent survivor")
            time.sleep(0.005)
        # Ensure the second request has time to enter decoding before the disconnect.
        seen = c.get("/slots")[0]["next_token"][0]["n_decoded"]
        while c.get("/slots")[0]["next_token"][0]["n_decoded"] < seen + 12:
            check(time.monotonic() < end, "no decoding progress")
            time.sleep(0.01)
    t, answer = survivor.result()
    check(answer == expected, "survivor differs from solo")
    c.drained()
    report(case="survivor", predicted=t["predicted_n"], seq=t["seq"])


def run(c, rounds):
    check(
        c.meta["seqs"] == 2 and c.meta["seq_ctx"] >= 65536,
        "Use two seats with >=65536 each",
    )
    controls = [
        c.chat(p, 96, cache_prompt=False, thinking_budget_tokens=1)[1] for p in PROMPTS
    ]
    check(controls[0] != controls[1], "controls must distinguish the two conversations")
    with ThreadPoolExecutor(max_workers=12) as pool:
        prefill_cut(c)
        retry(c, pool, controls, 96)
        for i in range(rounds):
            burst(c, pool)
            retry(c, pool, controls, 96)
            survivor(c, pool, controls[0])
            retry(c, pool, controls, 96)
            report(round=i + 1, metrics=c.drained())
    metrics = c.drained()
    check(metrics["requests_disconnected_total"] == 1 + 9 * rounds, metrics)
    report(passed=True, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    check(args.rounds >= 1, "empty run")
    run(Client(args.port), args.rounds)
