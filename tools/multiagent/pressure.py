"""Test direct exchange and third-party eviction of two conversations longer than the KV ring."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from client import Client, check, report, wait_idle


def overlap(c, parent):
    """Send a new child after generation has begun, then retry with both prompts resident."""
    child = " reply" * 11978
    _, parent_control = c.chat(parent, 64)
    with ThreadPoolExecutor(max_workers=2) as pool:

        def together():
            def progress():
                return c.get("/slots")[0]["next_token"][0]["n_decoded"]

            before = progress()
            main = pool.submit(c.chat, parent, 64)
            end = time.monotonic() + 10
            while progress() == before:
                check(
                    time.monotonic() < end and not main.done(), "parent never started"
                )
                time.sleep(0.01)
            other = pool.submit(c.chat, child, 16)
            while c.metrics()["requests_pending"] != 2:
                check(
                    not main.done() and not other.done() and time.monotonic() < end,
                    "clients did not overlap",
                )
                time.sleep(0.005)
            a, reply = main.result()
            b, child_answer = other.result()
            check(a["seq"] != b["seq"] and a["cache_n"] == 249977, a, b)
            check(reply == parent_control, "overlapping parent response changed")
            check(b["prompt_n"] + b["cache_n"] == 12000, b)
            report(
                turn="overlap",
                parent_reused=a["cache_n"],
                child_reused=b["cache_n"],
                child_queue_ms=b["queue_ms"],
                child_ttft_ms=b["ttft_ms"],
            )
            return b, child_answer

        first, original = together()
        check(first["cache_n"] == 0, "use an independent child prompt")
        _, child_control = c.chat(child, 16)
        again, reply = together()
        check(
            again["cache_n"] == 11999 and reply == child_control == original,
            "child mismatch",
        )


def run(c, test_overlap=False, idle_file=None):
    dual = c.meta["seqs"] == 2
    check(dual or not test_overlap, "overlap needs --seqs 2")
    check(
        c.meta["seq_ctx"] == 262144 and c.meta["kv_hot"] == (41984 if dual else 106496),
        "Use --ctx 262144 --kv q8 and the default ring",
    )
    parent = (
        Path(__file__).resolve().parents[2] / "bench/workloads/long250k.txt"
    ).read_text()
    child = " child" * 179978

    def turn(name, text, size, reuse=0, original=None):
        wait_idle(idle_file)
        t, answer = c.chat(text)
        report(
            turn=name,
            **{
                k: t[k]
                for k in (
                    "prompt_n",
                    "cache_n",
                    "prompt_ms",
                    "ttft_ms",
                    "swap_ms",
                    "cache_events",
                    "cache_memory",
                )
            },
        )
        check(
            t["prompt_n"] + t["cache_n"] == size and t["cache_n"] == reuse, name, size
        )
        check(t["predicted_n"] == 4 and not t["park_refused"], name)
        check(t["evicted_n"] == int(name == "interloper" and not dual), name)
        if dual and name.endswith("-direct"):
            check(not t["parked"] and not t["unparked"] and t["switched"], name)
        elif reuse:
            check(t["unparked"] and t["parked"], name)
            (restored,) = [e for e in t["cache_events"] if e["kind"] == "restore"]
            check(restored["handed"] and restored["reused"] == reuse, name)
        if original is not None:
            check(original == answer, name, "greedy response changed")
        return t, answer

    _, a = turn("parent", parent, 249978)
    _, b = turn("child", child, 180000)
    turn("parent-direct", parent, 249978, 249977, a)
    turn("child-direct", child, 180000, 179999, b)
    t, _ = turn("interloper", " other" * 1978, 2000)
    if dual:
        (parked,) = t["cache_events"]
        check(parked["handed"] and parked["tokens"] == 249981, parked)
        turn("parent-restored", parent, 249978, 249977, a)
        turn("child-restored", child, 180000, 179999, b)
        if test_overlap:
            wait_idle(idle_file)
            overlap(c, parent)
    else:
        (victim,) = [e for e in t["cache_events"] if e["kind"] == "evict"]
        check(
            victim["reason"] == "handover"
            and victim["handed"]
            and victim["tokens"] == 249981,
            "expected eviction of parent",
            victim,
        )
        turn("parent-replay", parent, 249978, 0, a)
        turn("child-after-replay", child, 180000, 179999, b)
    report(passed=True, metrics=c.drained())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="also overlap a 12K child with the parent",
    )
    parser.add_argument(
        "--idle-file", type=Path, help="optional idle signal, 1 when idle"
    )
    args = parser.parse_args()
    run(Client(args.port), args.overlap, args.idle_file)
