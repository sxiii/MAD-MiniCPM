"""Loopback-only release checks. Require a dedicated server and no other clients."""

import http.client
import json
import time
from contextlib import contextmanager


def check(ok, *info):
    if not ok:
        raise AssertionError(info)


def report(**info):
    print(json.dumps(info, separators=(",", ":"), allow_nan=False), flush=True)


def wait_idle(path, timeout=120):
    if not path:
        return 0.0
    start = time.monotonic()
    while path.read_text().strip() != "1":
        if time.monotonic() - start >= timeout:
            raise SystemExit(
                "Stopped while waiting for idle. Duration target incomplete."
            )
        time.sleep(1)
    return time.monotonic() - start


def validate(t, meta):
    events = t["cache_events"]
    check(t["evicted_n"] == sum(e["kind"] == "evict" for e in events), events)
    check(t["thinned_n"] == sum(e.get("thinned_n", 0) for e in events), events)
    check(
        t["park_refused"] == any(e.get("result") == "refused" for e in events), events
    )
    m = t["cache_memory"]
    cap = meta["host_cache_budget_bytes"]
    parts = (
        "resident_kv",
        "spare_kv",
        "active_checkpoint",
        "free_checkpoint",
        "parked_payload",
        "parked_plane",
    )
    check(m["budget_bytes"] == cap, m)
    check(m["resident_kv_bytes"] == meta["resident_host_kv_bytes"], m)
    check(m["total_bytes"] == sum(m[k + "_bytes"] for k in parts), m)
    check(
        m["total_bytes"] <= m["peak_bytes"] and (cap is None or m["peak_bytes"] <= cap),
        m,
    )
    check(m["shelf_bytes"] == m["parked_payload_bytes"] + m["parked_token_bytes"], m)
    check(m["shelf_bytes"] <= meta["park_budget_bytes"], m)


class Client:
    def __init__(self, port):
        self.port = port
        model = self.get("/v1/models")["data"][0]
        self.model = model["id"]
        self.meta = model["meta"]["engine"]
        report(model=self.model, engine=self.meta)
        check(self.metrics()["requests_total"] == 0, "Start a dedicated fresh server")

    @contextmanager
    def open(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=360)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request(
                    "POST", path, json.dumps(body), {"Content-Type": "application/json"}
                )
            with conn.getresponse() as r:
                yield r
        finally:
            conn.close()

    def get(self, path):
        with self.open(path) as r:
            check(r.status == 200, r.status, path)
            return json.load(r)

    def metrics(self):
        with self.open("/metrics") as r:
            check(r.status == 200, r.status)
            rows = r.read().decode().splitlines()
        return {
            key.removeprefix("amd_engine_"): float(value)
            for key, value in (s.split() for s in rows if s.startswith("amd_engine_"))
        }

    def drained(self, timeout=30):
        end = time.monotonic() + timeout
        while True:
            m = self.metrics()
            check(m["request_failures_total"] == 0, m)
            if m["requests_pending"] == 0:
                check(self.get("/health")["loaded"], "model unloaded")
                return m
            check(time.monotonic() < end, "queue did not drain", m)
            time.sleep(0.05)

    def request(self, text, n=4, **options):
        return self.open(
            "/v1/chat/completions",
            dict(
                model=self.model,
                messages=[{"role": "user", "content": text}],
                temperature=0,
                seed=1,
                max_tokens=n,
                **options,
            ),
        )

    def chat(self, text, n=4, **options):
        with self.request(text, n, **options) as r:
            reply = json.load(r)
            check(r.status == 200, r.status, reply.get("error"))
        t = reply["timings"]
        validate(t, self.meta)
        check(reply["usage"]["prompt_tokens"] == t["cache_n"] + t["prompt_n"], t)
        return t, reply["choices"][0]["message"]
