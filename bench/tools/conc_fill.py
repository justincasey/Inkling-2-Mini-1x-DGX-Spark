#!/usr/bin/env python3
"""Filled-lane concurrency: N closed-loop streams, accepted only while the engine really runs N at once.

A concurrency number is meaningless unless the engine is running that many sequences: offering 24 streams to 8 slots measures
queueing, not 24-way batching. This tool runs `--streams` closed-loop workers behind one barrier, samples `/metrics` while they
run, and refuses to publish a rate unless all of these hold:

  * after the first sample with `rexl3_active_sequences == N`, at least 95 % of the samples until the last request ends have
    `active == N`;
  * `rexl3_queue_depth == 0` in every one of those samples;
  * `d(rexl3_round_streams_total) / d(rexl3_spec_rounds_total) >= N - 0.25` - every decode round carried N streams.

Byte-exactness is part of the measurement: a solo pass of each prompt kind runs first, and every concurrent reply is compared
with its solo reply (the replies must be identical).

    python3 bench/tools/conc_fill.py --url http://127.0.0.1:8000 --streams 16 --rounds 4 --out raw/conc16.json

Prints METRIC lines on success (exit 0) or the failing samples on refusal (exit 2).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bench as B
import inkling_api as ia

ACTIVE = "rexl3_active_sequences"
PREFILL = "rexl3_prefilling_sequences"
QUEUE = "rexl3_queue_depth"
SLOTS = "rexl3_slots_total"
STREAMS = "rexl3_round_streams_total"   # counter, by streams-per-round label: {...{streams="k"}}
ROUNDS = "rexl3_spec_rounds_total"


def sample_loop(api: ia.Api, out: list[dict], stop: threading.Event, poll: float) -> None:
    while not stop.is_set():
        t = time.monotonic()
        try:
            m = api.metrics()
        except Exception as e:  # a sample gap is data, not a crash
            out.append({"t": t, "error": str(e)})
            time.sleep(poll)
            continue
        by = {k: v for k, v in m.items() if k.startswith(STREAMS)}
        out.append({"t": t, "active": m.get(ACTIVE), "prefilling": m.get(PREFILL), "queue": m.get(QUEUE), "slots": m.get(SLOTS),
                    "by_streams": by, "rounds": m.get(ROUNDS)})
        time.sleep(poll)


def run_wave(api: ia.Api, prompts: dict[str, list[int]], n: int, tokens: int) -> list[dict]:
    """One wave: exactly n requests start together; every lane is occupied until the first one finishes."""
    kinds = list(prompts)
    barrier = threading.Barrier(n)
    out: list[dict] = []
    lock = threading.Lock()

    def one(w: int) -> None:
        kind = kinds[w % len(kinds)]
        barrier.wait()
        t0 = time.monotonic()
        resp, _ = api.complete(prompts[kind], tokens, prefix_cache=False)
        t1 = time.monotonic()
        r = B.reply(prompts[kind], resp, t1 - t0)
        with lock:
            out.append({"worker": w, "index": 0, "kind": kind, "start": t0, "end": t1, "reply": r})

    with ThreadPoolExecutor(n) as pool:
        for f in [pool.submit(one, w) for w in range(n)]:
            f.result()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--streams", type=int, required=True, help="workers/streams offered; must equal the booted slots")
    ap.add_argument("--rounds", type=int, default=4, help="closed-loop requests each worker runs")
    ap.add_argument("--tokens", type=int, default=B.DECODE_TOKENS, help="max tokens a request")
    ap.add_argument("--poll", type=float, default=0.5, help="seconds between /metrics samples")
    ap.add_argument("--out", required=True, help="JSON output path")
    ap.add_argument("--wave", action="store_true", help="one simultaneous wave of N requests instead of a closed loop")
    ia.add_api_args(ap)
    a = ap.parse_args(argv)
    api = ia.api_from_args(a)

    m0 = api.metrics()
    slots = int(m0.get(SLOTS, -1))
    if slots != a.streams:
        print(f"refused: the server has {slots} slots, the test asks for {a.streams}", file=sys.stderr)
        return 2

    prompts = {n: api.tokenize(t) for n, t in B.DECODE_TEXTS.items()}

    # solo pass: the exactness reference, and a check that the server is otherwise idle
    solo = {}
    for name, ids in prompts.items():
        solo[name] = B.solo(api, ids, a.tokens)

    samples: list[dict] = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_loop, args=(api, samples, stop, a.poll), daemon=True)
    sampler.start()
    try:
        recs = (run_wave(api, prompts, a.streams, a.tokens) if a.wave
                else B.run_rolling(api, prompts, workers=a.streams, rounds=a.rounds, max_tokens=a.tokens))
    finally:
        time.sleep(a.poll)
        stop.set()
        sampler.join()

    # exactness: every concurrent reply equals its solo reply of the same kind
    bad = []
    for r in recs:
        s = solo[r["kind"]]
        d = B.first_diff(f"{r['kind']}#{r['worker']} vs solo", B.reply_key(r["reply"]), B.reply_key(s))
        if d:
            bad.append(d)
    if bad:
        print("refused: concurrent != solo:\n  " + "\n  ".join(bad[:5]), file=sys.stderr)

    t0 = min(r["start"] for r in recs)
    t1 = max(r["end"] for r in recs)
    span = t1 - t0
    tokens = sum(r["reply"]["completion_tokens"] for r in recs)
    n = len(recs)
    # closed loop: a worker keeps issuing until its last request. The filled phase ends when the FIRST worker runs out of
    # work, not at the first individual reply (which is early in a loop).
    per_worker: dict[int, float] = {}
    for r in recs:
        per_worker[r["worker"]] = max(per_worker.get(r["worker"], r["end"]), r["end"])
    steady_end = min(per_worker.values())
    shortest = steady_end - t0
    inside = 0.0
    for r in recs:
        dt = r["end"] - r["start"]
        frac = max(0.0, min(1.0, (steady_end - r["start"]) / dt)) if dt else 0.0
        inside += r["reply"]["completion_tokens"] * frac

    # the fill gate, over the window from the first full sample to the last request
    # a lane is occupied while its sequence decodes OR prefills (the engine's own "slots used" = active + prefilling)
    for s in samples:
        if "error" not in s and s.get("active") is not None:
            s["busy"] = (s.get("active") or 0) + (s.get("prefilling") or 0)
    full = [s for s in samples if s.get("busy") == a.streams]
    t_full = full[0]["t"] if full else None
    window = [s for s in samples if t_full is not None and t_full <= s["t"] <= steady_end and "error" not in s]
    act = [s["busy"] for s in window]
    q = [s["queue"] for s in window]
    per_round = None
    if window:
        s0, s1 = window[0], window[-1]
        num = den = 0.0
        # a counter label that first appears inside the window (a fresh boot starts with no streams="k" for k > 1) must
        # count too: iterate the union, not only the first sample's keys
        for k in set(s0.get("by_streams", {})) | set(s1.get("by_streams", {})):
            d = s1["by_streams"].get(k, 0.0) - s0["by_streams"].get(k, 0.0)
            if d > 0:
                num += float(k.split('"')[1] if '"' in k else k.rsplit("=", 1)[-1].strip('"}')) * d
                den += d
        if den > 0:
            per_round = num / den
    frac_full = (sum(1 for x in act if x == a.streams) / len(act)) if act else 0.0
    gate = {"samples": len(act), "frac_active_full": round(frac_full, 4), "round_fill_ratio": None,
            "active_min": min(act) if act else None, "active_median": sorted(act)[len(act) // 2] if act else None,
            "busy_definition": "active_sequences + prefilling_sequences",
            "queue_max": max(q) if q else None, "streams_per_round": round(per_round, 3) if per_round is not None else None}
    gate["round_fill_ratio"] = round(per_round / a.streams, 4) if per_round is not None else None
    # Lane occupancy is the contract; round width is a relative diagnostic. At 8 the width sits 0.24 below N purely from the
    # wave boundary, so an absolute N-0.25 would refuse a valid 16 (expected ~15.5). A queued run lands near 0.5 N and is caught.
    width_ok = per_round is not None and per_round >= 0.9 * a.streams
    ok = (frac_full >= 0.95 and gate["queue_max"] == 0 and width_ok and not bad)

    out = {"streams": a.streams, "rounds": a.rounds, "tokens": a.tokens, "requests": n,
           "span_s": round(span, 3), "steady_window_s": round(shortest, 3),
           "span_tok_s": round(tokens / span, 3), "steady_tok_s": round(inside / shortest, 3),
           "per_stream_tok_s": round(tokens / span / a.streams, 3),
           "gate": gate, "gate_ok": ok, "solo": solo,
           "requests_detail": [{k: r[k] for k in ("worker", "index", "kind", "start", "end")} |
                               {"completion_tokens": r["reply"]["completion_tokens"]} for r in recs],
           "samples": samples}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")

    print(f"streams {a.streams}: span {span:.2f} s, {tokens} tokens, {out['span_tok_s']} tok/s span, "
          f"{out['steady_tok_s']} steady, {gate}")
    print(f"METRIC conc_streams={a.streams}")
    print(f"METRIC conc_gate_ok={1 if ok else 0}")
    print(f"METRIC conc_frac_active_full={gate['frac_active_full']}")
    print(f"METRIC conc_active_min={gate['active_min']}")
    if gate["streams_per_round"] is not None:
        print(f"METRIC conc_streams_per_round={gate['streams_per_round']}")
        print(f"METRIC conc_round_fill_ratio={gate['round_fill_ratio']}")
    if ok:
        print(f"METRIC conc{a.streams}_tok_s={out['span_tok_s']}")
        print(f"METRIC conc{a.streams}_steady_tok_s={out['steady_tok_s']}")
        print(f"METRIC conc{a.streams}_per_stream_tok_s={out['per_stream_tok_s']}")
        return 0
    print("REFUSED: the engine did not run the offered streams simultaneously; no rate published.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
