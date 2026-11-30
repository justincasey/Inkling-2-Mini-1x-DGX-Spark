#!/usr/bin/env python3
"""stall.py: the longest gap a decoding stream sees while another request prefills a long prompt (the inter-token cost of the chunk size).

    python3 stall.py --url http://HOST:8000 --model NAME --prompt-tokens 32768 --stream-tokens 24

One request for a long prompt (a deterministic word soup of roughly `prompt-tokens` tokens) is sent first without waiting; as soon as it
is in flight, a second, short request is sent with `stream=True` and the wall time of every SSE token is recorded. The report is the
stream's longest gap (the prefill chunk's atomicity: the stream waits for the chunk in flight), its first-token time and the long request's
prefill time. Only the standard library.

The gap a stream sees is what the engine's chunk cap bounds: with a sequence generating, the competing prefill takes chunks of
`PREFILL_STEP_ROWS` (4,096 rows on the Mini); a prefill nothing is waiting behind takes the configured `--prefill-chunk` (8,192).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request

WORDS = ("the of and to in a is that for it as was with be by on not he i this are or his from at which but have an they you were her "
         "all she there would their we him been has when who will more no if out so said what up its about into than them can only other "
         "new some could time these two may then do first any my now such like our over man me even most made after also did many before must").split()


def soup(n: int, seed: int) -> str:
    """About n tokens of prose a tokenizer splits into many words: a rotating window over WORDS plus the seed, so two requests differ."""
    out, i, k = [], 0, seed
    while i < n:
        chunk = WORDS[(k + i) % len(WORDS)]
        out.append(chunk)
        if (k + i) % 7 == 0:
            out.append(str((k * 31 + i) % 10007))
        i += 1
    return " ".join(out[:n])


def post(url: str, body: dict, stream: bool):
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=3600)


def long_request(args, marks: dict) -> None:
    t0 = time.time()
    r = post(args.url, {"model": args.model, "prompt": soup(args.prompt_tokens, 3), "max_tokens": 1, "temperature": 0,
                        "stream": False}, False)
    body = json.loads(r.read())
    marks["long_s"] = time.time() - t0
    marks["long_usage"] = body.get("usage", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-tokens", type=int, default=32768)
    ap.add_argument("--stream-tokens", type=int, default=24)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    marks: dict = {}
    th = threading.Thread(target=long_request, args=(a, marks))
    th.start()
    time.sleep(1.0)                                   # the long request is in flight (its prefill has begun)
    times = []
    t0 = time.time()
    r = post(a.url, {"model": a.model, "prompt": "The prefill test asks for one sentence and then keeps talking.", "max_tokens":
                     a.stream_tokens, "temperature": 0, "stream": True}, True)
    for line in r:
        if b"data:" not in line or b"[DONE]" in line:
            continue
        times.append(time.time() - t0)
    th.join()
    gaps = [b - a_ for a_, b in zip(times, times[1:])]
    out = {"label": a.label, "prompt_tokens_asked": a.prompt_tokens, "stream_tokens": len(times),
           "stream_first_s": round(times[0], 3) if times else None,
           "stream_max_gap_s": round(max(gaps), 3) if gaps else None,
           "stream_span_s": round(times[-1], 3) if times else None,
           "long_s": round(marks.get("long_s", -1), 3), "long_usage": marks.get("long_usage")}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
