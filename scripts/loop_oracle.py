#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""loop_oracle.py: does the exact-arithmetic reference forward of the pack reproduce the engine's looping greedy replies?

The engine's greedy reply of a raw-text prompt (stored by `loop_probe.py run`) is teacher-forced through the oracle
(`oracle/inkling2_ref.py`, CPU, float64 with a bit-exact EXL3 decoder): at every generated position the oracle's logits
give its argmax, the margin top1 - top2 and the rank of the engine's token. Three subcommands:

  loop_oracle.py texts OUT.json NAME...
        the prompt text of each named probe prompt (`prose`, `code`, `structured`, `json`, `extra00`..`extra29`), from
        `loop_probe.py` (stdlib only, runs anywhere)
  loop_oracle.py run --pack DIR --oracle DIR --replies loop-text.json --texts texts.json --out DIR --emulate MODE NAME...
        on the node: tokenizes each prompt with the PACK's tokenizer (`tokenizer.json`, no add_special_tokens, as the
        server's /tokenize), asserts the token count equals the stored `prompt_len`, runs ONE forward over
        prompt + generated[:-1] (every generated position predicted from the prefix the engine had), writes
        OUT/NAME.MODE.json (per position: oracle argmax, top-1 and top-2 logits and the top-2 id, the engine token's
        logit and rank). Needs the oracle's Python environment (torch, numpy, tokenizers); MODE is `Emulation.parse`'s
        spelling (`none`, `engine`)
  loop_oracle.py freerun --pack DIR --oracle DIR --replies loop-text.json --texts texts.json --out FILE.json --emulate MODE
                         --new-tokens N NAME
        the oracle's own greedy continuation (KV cache, one row a step: about 0.5 to 1 minute for a step on the node's
        expert decode) of one prompt for N tokens, with the margin of every step; `analyze` reports where it first leaves the
        engine's reply and whether it loops itself
  loop_oracle.py analyze --replies loop-text.json --tables DIR [--out analysis.json]
        stdlib only: per reply and mode the report of the record (agreement, first difference, loop onset, margins
        before and inside the loop region, verdict)

Loop onset (`loop_onset`), a generated index g (the position that predicts generated[g]):
  periodic  the reply has a periodic tail (`loop_probe.periodic_tail`, period p, the last 4 x p ids repeat a block): the
            smallest g such that generated[i] == generated[i + p] for every i >= g (the start of the maximal
            p-periodic suffix)
  novelty   no periodic tail: the 4-gram starting at i is NEW if no earlier start j < i has the same four ids; the onset
            is last_new_start + 4, the first token from which every 4-gram that ends there or later was already seen
            (the reply only repeats itself from there on); none when the last 4-gram of the reply is still new
  none      neither: no onset (the whole reply is "before")
`loop_probe`'s own distinct-4-gram test (ratio < 0.5 on the whole reply) is degenerate as an onset (a reply that is
under 0.5 as a whole is under it from index 0), so it is not used for the position; the flag `loop` of the stored reply
is reported next to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bench", "tools"))

REPS = 4  # the 4 of the 4-gram and of `periodic_tail`'s reps; both are the probe's definition


# ---------------------------------------------------------------- loops (pure, stdlib)

def distinct4(ids: list[int]) -> float:
    g = [tuple(ids[i: i + 4]) for i in range(len(ids) - 3)]
    return len(set(g)) / max(len(g), 1)


def periodic_tail(ids: list[int], max_period: int = 64, reps: int = REPS) -> int | None:
    """Same definition as `loop_probe.periodic_tail` (the smallest p <= max_period whose last reps x p ids repeat)."""
    n = len(ids)
    for p in range(1, max_period + 1):
        if n < reps * p:
            break
        tail = ids[n - reps * p:]
        if all(tail[i] == tail[i % p] for i in range(len(tail))):
            return p
    return None


def periodic_onset(ids: list[int], p: int) -> int:
    """The smallest g with ids[i] == ids[i + p] for every i >= g (the maximal p-periodic suffix starts there)."""
    g = len(ids) - p
    while g > 0 and ids[g - 1] == ids[g - 1 + p]:
        g -= 1
    return g


def novelty_onset(ids: list[int]) -> int | None:
    """last start of a first-occurring 4-gram + 4; None when the reply's last 4-gram is new (it never settles) or the
    reply is shorter than 4 ids."""
    n = len(ids)
    if n < 4:
        return None
    seen: set[tuple] = set()
    last_new = -1
    for i in range(n - 3):
        t = tuple(ids[i: i + 4])
        if t not in seen:
            seen.add(t)
            last_new = i
    if last_new == n - 4:
        return None
    return last_new + 4


def loop_onset(ids: list[int]) -> dict:
    p = periodic_tail(ids)
    if p is not None:
        return {"kind": "periodic", "onset": periodic_onset(ids, p), "period": p}
    nv = novelty_onset(ids)
    if nv is not None:
        return {"kind": "novelty", "onset": nv, "period": None}
    return {"kind": "none", "onset": None, "period": None}


# ---------------------------------------------------------------- statistics (pure)

def percentile(xs: list[float], q: float) -> float | None:
    """Linear interpolation between order statistics (numpy's default); None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def stats(xs: list[float]) -> dict:
    return {"n": len(xs), "median": percentile(xs, 50), "p10": percentile(xs, 10), "min": min(xs) if xs else None}


# ---------------------------------------------------------------- the forward (node)

def row_stats(logits_row, engine_tok: int) -> dict:
    """One row of logits (a torch vector): the first-max argmax, top-2 values, the engine token's logit and its rank
    (1 + the number of strictly larger logits)."""
    import torch

    x = torch.nan_to_num(logits_row.to(torch.float64), nan=float("-inf"))
    top = torch.topk(x, 2)
    am = int(torch.argmax(x))
    el = float(x[engine_tok])
    return {"argmax": am, "top1": float(x[am]), "top2": float(top.values[1]), "top2_id": int(top.indices[1]),
            "engine_logit": el, "rank": 1 + int((x > el).sum())}


def freerun_report(engine: list[int], free: list[int]) -> dict:
    """The oracle's own greedy continuation against the engine's reply (the same prompt): the first index at which they
    differ (None: the common prefix is all of the shorter one), and the oracle's own loop flags over its N tokens."""
    n = min(len(engine), len(free))
    first = next((i for i in range(n) if engine[i] != free[i]), None)
    p = periodic_tail(free)
    return {"tokens": len(free), "first_difference": first, "same_as_engine_tokens": n if first is None else first,
            "distinct4": distinct4(free), "periodic_tail": p,
            "onset": loop_onset(free), "engine_periodic_tail_same_period": periodic_tail(engine[:len(free)]) == p and p is not None}


def freerun(a) -> int:
    sys.path.insert(0, a.oracle)
    import torch
    from tokenizers import Tokenizer

    from inkling2_ref import Emulation, Inkling2LoopConfig, Inkling2LoopRef, generate
    from pack import PackExperts, PackIndex, PackWeights

    if a.threads:
        torch.set_num_threads(a.threads)
    name = a.names[0]
    with open(a.replies) as f:
        rep = json.load(f)["replies"][name]
    with open(a.texts) as f:
        text = json.load(f)[name]
    tok = Tokenizer.from_file(os.path.join(a.pack, "tokenizer.json"))
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) != rep["prompt_len"]:
        raise SystemExit(f"{name}: the pack tokenizer gives {len(ids)} prompt ids, the stored reply says {rep['prompt_len']}")
    with open(os.path.join(a.pack, "config.json")) as f:
        cfg = Inkling2LoopConfig.from_hf(json.load(f))
    em = Emulation.parse(a.emulate)
    ix = PackIndex(a.pack)
    experts = PackExperts(ix, workers=a.workers)
    model = Inkling2LoopRef(cfg, PackWeights(ix, int(a.weight_cache_gib * (1 << 30))), experts, emulate=em)
    try:
        t0 = time.time()
        res = generate(model, ids, a.new_tokens, record=False)
        secs = time.time() - t0
    finally:
        experts.close()
    gen = [int(t) for t in res["tokens"][len(ids):]]
    rows = res["logits"][len(ids) - 1:]
    cols = [row_stats(rows[i], gen[i]) for i in range(len(gen))]
    out = {"name": name, "mode": a.emulate.replace(",", "+"), "emulate_tag": em.tag, "prompt_len": len(ids), "new_tokens": a.new_tokens,
           "seconds": round(secs, 1), "generated": gen, "engine": [int(t) for t in rep["generated"][:a.new_tokens]],
           "top1": [c["top1"] for c in cols], "top2": [c["top2"] for c in cols]}
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"{name} freerun {out['mode']}: {len(gen)} tokens in {secs:.0f}s, first difference from the engine: "
          f"{freerun_report(out['engine'], gen)['first_difference']}", flush=True)
    return 0


def run(a) -> int:
    sys.path.insert(0, a.oracle)
    import torch
    from tokenizers import Tokenizer

    from inkling2_ref import Emulation, Inkling2LoopConfig, Inkling2LoopRef
    from pack import PackExperts, PackIndex, PackWeights

    if a.threads:
        torch.set_num_threads(a.threads)
    with open(a.replies) as f:
        replies = json.load(f)["replies"]
    with open(a.texts) as f:
        texts = json.load(f)
    tok = Tokenizer.from_file(os.path.join(a.pack, "tokenizer.json"))
    with open(os.path.join(a.pack, "config.json")) as f:
        cfg = Inkling2LoopConfig.from_hf(json.load(f))
    em = Emulation.parse(a.emulate)
    mode = a.emulate.replace(",", "+")
    ix = PackIndex(a.pack)
    experts = PackExperts(ix, workers=a.workers)
    model = Inkling2LoopRef(cfg, PackWeights(ix, int(a.weight_cache_gib * (1 << 30))), experts, emulate=em)
    os.makedirs(a.out, exist_ok=True)
    try:
        for name in a.names:
            path = os.path.join(a.out, f"{name}.{mode}.json")
            if os.path.exists(path) and not a.force:
                print(f"{name} {mode}: exists, skipped", flush=True)
                continue
            rep = replies[name]
            ids = tok.encode(texts[name], add_special_tokens=False).ids
            if len(ids) != rep["prompt_len"]:
                raise SystemExit(f"{name}: the pack tokenizer gives {len(ids)} prompt ids, the stored reply says {rep['prompt_len']}")
            gen = [int(t) for t in rep["generated"]]
            seq = ids + gen[:-1]
            t0 = time.time()
            out = model.forward(seq)
            secs = time.time() - t0
            rows = out.logits[len(ids) - 1:]
            assert rows.shape[0] == len(gen), (rows.shape, len(gen))
            cols = [row_stats(rows[i], gen[i]) for i in range(len(gen))]
            table = {
                "name": name, "mode": mode, "emulate_tag": em.tag, "prompt_len": len(ids), "seq_len": len(seq),
                "n_positions": len(gen), "seconds": round(secs, 1), "prompt_ids": ids, "engine": gen,
                "prompt_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                **{k: [c[k] for c in cols] for k in ("argmax", "top1", "top2", "top2_id", "engine_logit", "rank")},
            }
            with open(path + ".tmp", "w") as f:
                json.dump(table, f)
            os.replace(path + ".tmp", path)
            hit = sum(1 for i in range(len(gen)) if table["argmax"][i] == gen[i])
            print(f"{name} {mode}: {len(seq)} tokens forward in {secs:.0f}s, argmax == engine at {hit}/{len(gen)}", flush=True)
    finally:
        experts.close()
    return 0


# ---------------------------------------------------------------- the report (stdlib)

def analyze_table(rep: dict, tb: dict) -> dict:
    gen = [int(t) for t in rep["generated"]]
    n = tb["n_positions"]
    if tb["engine"] != gen or n != len(gen):
        raise SystemExit(f"{tb['name']}: the table's engine ids are not the stored reply's")
    am, rank = tb["argmax"], tb["rank"]
    margin = [tb["top1"][i] - tb["top2"][i] for i in range(n)]
    eq = [am[i] == gen[i] for i in range(n)]
    diffs = [i for i in range(n) if not eq[i]]
    lo = loop_onset(gen)
    on = lo["onset"]
    before = list(range(0, on)) if on is not None else list(range(n))
    inside = list(range(on, n)) if on is not None else []
    first = None
    if diffs:
        i = diffs[0]
        first = {"position": i, "margin": margin[i], "rank": rank[i], "engine_token": gen[i], "oracle_token": am[i],
                 "engine_logit": tb["engine_logit"][i], "oracle_logit": tb["top1"][i]}
    d_ranks = [rank[i] for i in diffs]
    inside_diffs = [i for i in diffs if on is not None and i >= on]
    return {
        "name": tb["name"], "mode": tb["mode"], "emulate_tag": tb["emulate_tag"], "prompt_len": tb["prompt_len"],
        "loop": rep["loop"], "distinct4": distinct4(gen), "periodic_tail": rep.get("periodic_tail"),
        "positions": n, "match": n - len(diffs), "match_fraction": (n - len(diffs)) / n,
        "differing": len(diffs), "first_difference": first,
        "rank_of_differing": {"max": max(d_ranks) if d_ranks else None, "median": percentile(d_ranks, 50)},
        "rank_le_2": sum(1 for r in rank if r <= 2), "rank_1": sum(1 for r in rank if r == 1),
        "differing_margin_lt_0_1": sum(1 for i in diffs if margin[i] < 0.1),
        "differing_margin_max": max((margin[i] for i in diffs), default=None),
        "differences": [{"position": i, "margin": margin[i], "rank": rank[i]} for i in diffs],
        "onset": lo, "margin_all": stats(margin),
        "margin_before": stats([margin[i] for i in before]),
        "margin_inside": stats([margin[i] for i in inside]),
        "inside_positions": len(inside), "inside_match": len(inside) - len(inside_diffs),
        "inside_all_equal": (len(inside_diffs) == 0) if inside else None,
        "forward_seconds": tb["seconds"],
    }


def verdict(r: dict) -> str:
    n = r["positions"]
    if r["differing"] == 0:
        return (f"{r['name']} [{r['mode']}]: reproduced by exact arithmetic: the oracle's argmax equals the engine's token at "
                f"all {n} positions" + (f" (loop region of {r['inside_positions']} positions included)" if r["inside_positions"] else ""))
    f = r["first_difference"]
    where = ""
    if r["inside_positions"]:
        where = f"; in the loop region {r['inside_match']} of {r['inside_positions']} positions agree"
    return (f"{r['name']} [{r['mode']}]: diverges at position {f['position']} with margin {f['margin']:.4g} (engine token at rank "
            f"{f['rank']}); {r['match']} of {n} positions agree{where}")


def analyze(a) -> int:
    with open(a.replies) as f:
        replies = json.load(f)["replies"]
    rows = []
    for fn in sorted(os.listdir(a.tables)):
        if not fn.endswith(".json") or fn.count(".") < 2:
            continue
        with open(os.path.join(a.tables, fn)) as f:
            tb = json.load(f)
        rows.append(analyze_table(replies[tb["name"]], tb))
    for r in rows:
        r["verdict"] = verdict(r)
    res = {"rows": rows}
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    for r in rows:
        print(r["verdict"])
    return 0


def texts(a) -> int:
    import bench
    import loop_probe as lp

    allt = dict(bench.DECODE_TEXTS)
    allt.update({f"extra{i:02d}": t for i, t in enumerate(lp.EXTRA)})
    bad = [n for n in a.names if n not in allt]
    if bad:
        raise SystemExit(f"unknown prompt names: {bad}")
    with open(a.out, "w") as f:
        json.dump({n: allt[n] for n in a.names}, f, indent=1)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("texts")
    t.add_argument("out")
    t.add_argument("names", nargs="+")
    t.set_defaults(fn=texts)
    r = sub.add_parser("run")
    r.add_argument("--pack", required=True)
    r.add_argument("--oracle", required=True, help="the oracle directory (inkling2_ref.py, pack.py ...)")
    r.add_argument("--replies", required=True)
    r.add_argument("--texts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--emulate", default="none")
    r.add_argument("--workers", type=int, default=0)
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--weight-cache-gib", type=float, default=0.0)
    r.add_argument("--force", action="store_true")
    r.add_argument("names", nargs="+")
    r.set_defaults(fn=run)
    fr = sub.add_parser("freerun")
    for arg, kw in (("--pack", {"required": True}), ("--oracle", {"required": True}), ("--replies", {"required": True}),
                    ("--texts", {"required": True}), ("--out", {"required": True}), ("--emulate", {"default": "none"}),
                    ("--workers", {"type": int, "default": 0}), ("--threads", {"type": int, "default": 0}),
                    ("--weight-cache-gib", {"type": float, "default": 0.0}), ("--new-tokens", {"type": int, "required": True})):
        fr.add_argument(arg, **kw)
    fr.add_argument("names", nargs=1)
    fr.set_defaults(fn=freerun)
    an = sub.add_parser("analyze")
    an.add_argument("--replies", required=True)
    an.add_argument("--tables", required=True)
    an.add_argument("--out")
    an.set_defaults(fn=analyze)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
