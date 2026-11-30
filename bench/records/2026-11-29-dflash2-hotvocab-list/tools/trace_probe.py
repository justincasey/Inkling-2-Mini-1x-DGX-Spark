#!/usr/bin/env python3
"""One decode request long enough to leave steady round-trace lines, so a boot's proposal time can be read from its log.

Usage: trace_probe.py [--url http://127.0.0.1:8000] [--tokens 3600] [--max-tokens 64]
Prints the request's usage; the caller greps the server log for `rexl3 event=round_trace` and takes the median of
`proposed - c_committed` over the last rounds (the proposal includes the block and the head rows).
"""
import argparse, json, urllib.request


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--tokens", type=int, default=3600)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    text = " ".join(
        "The archive holds records from the harbour office, the customs ledger, the ship manifests and the letters of the "
        "collector of customs for the years that follow." for _ in range(400)
    )
    ids = post(f"{a.url}/tokenize", {"text": text})["tokens"]
    ids = ids[: a.tokens]
    r = post(f"{a.url}/v1/completions", {"model": "inkling-2-mini-1x-dgx-spark", "prompt": ids, "max_tokens": a.max_tokens,
                                          "temperature": 0, "prefix_cache": False})
    print(json.dumps(r.get("usage"), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
