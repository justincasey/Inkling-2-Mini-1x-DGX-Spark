#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One decode request of a fixed shape, for the nsys / round-trace A/B of the glue fusions.

A prose prompt of about 3,687 tokens (the shape of the 2026-11-29 qkv-baseline's one-row window), greedy, `--tokens` completion tokens, sent as
token ids so the prompt is the same bytes on every boot. Prints the usage (the real prompt token count, the drafted/accepted counters and the
rounds) and the reply's ids: the two sides of an A/B must print the same ids line for line, which is a reply check, not a timing one.

  python3 one_request.py --url http://node-1:8000 --tokens 128 --out raw/one-request.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "bench", "tools"))
import inkling_api as ia  # noqa: E402

PROMPT_TOKENS = 3687
SUFFIX = "\n\nQuestion: Which three people appear most often in the notes above?\nAnswer:"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://node-1:8000")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    api = ia.Api(a.url)
    tail = api.tokenize(SUFFIX)
    ids: list[int] = []
    i = 0
    while len(ids) < a.prompt_tokens - len(tail):
        ids += api.tokenize(" ".join(ia.filler_sentences(800, 7000 + i)))
        i += 1
    ids = ids[: a.prompt_tokens - len(tail)] + tail
    resp, _ = api.complete(ids, a.tokens)
    gen, text = ia.generated_ids(resp)
    usage = resp.get("usage") or {}
    out = {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": ia.cached_tokens(usage),
        "spec": ia.spec_counters(usage),
        "ids": gen,
        "text_sha256": __import__("hashlib").sha256(text.encode()).hexdigest(),
    }
    print(json.dumps({k: v for k, v in out.items() if k != "ids"}, indent=1))
    print("ids:", " ".join(str(x) for x in gen))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
