"""Probe both sides of the swap and KV ring boundaries with a real Qwen tokenizer."""

import argparse

from client import Client, check, report


def run(c):
    check(
        c.meta["seqs"] == 1 and c.meta["kv_hot"] == 4096,
        "Set KV_HOT=4096 --seqs 1 --ctx 65536 --kv q8",
    )
    # Four generated tokens leave three in KV. The prompt-end checkpoint used
    # for retry is one position before the end of the rendered prompt.
    words = (
        " red",
        " blue",
        " green",
        " white",
        " black",
        " brown",
        " gold",
        " yellow",
        " gray",
    )
    for pos, word in zip(
        (1023, 1024, 1025, 1027, 1028, 1029, 4095, 4096, 4097), words, strict=True
    ):
        text = word * (pos - 25)
        t, original = c.chat(text)
        check(
            t["cache_n"] == 0 and t["prompt_n"] + 3 == pos and t["predicted_n"] == 4,
            pos,
            t,
        )
        other, _ = c.chat("Small unrelated request.")
        check(
            other["parked"] == (pos >= 1024) and not other["park_refused"], pos, other
        )
        mode = None
        if other["parked"]:
            (park,) = [e for e in other["cache_events"] if e["kind"] == "park"]
            mode = park["reason"]
            check(
                park["tokens"] == pos
                and mode == ("handover" if pos > 4096 else "copy"),
                park,
            )
        retry, answer = c.chat(text)
        expected = pos - 4 if pos >= 1028 else 0
        check(
            retry["cache_n"] == expected and retry["unparked"] == bool(expected),
            pos,
            retry,
        )
        check(answer == original, "retry changed", pos)
        report(fed=pos, park=mode, reused=retry["cache_n"], read=retry["prompt_n"])
    report(passed=True, metrics=c.drained())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    run(Client(parser.parse_args().port))
