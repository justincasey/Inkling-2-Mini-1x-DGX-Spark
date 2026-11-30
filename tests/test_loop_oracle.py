#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit check of scripts/loop_oracle.py's report arithmetic (no node, no torch): the loop onset of a reply, the percentile used for the
margin statistics, and the per-reply numbers (agreement, first difference, margins before and inside the loop region).

    python3 tests/test_loop_oracle.py

Ends with the line `test_loop_oracle: N passed, 0 failed` (exit 1 and `F failed` when a test fails).
"""

from __future__ import annotations

import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "bench", "tools"))
import loop_oracle as lo  # noqa: E402
import loop_probe as lp  # noqa: E402


def test_percentile_interpolates_like_numpy() -> None:
    assert lo.percentile([], 50) is None
    assert lo.percentile([7.0], 10) == 7.0
    xs = [4.0, 1.0, 3.0, 2.0]
    assert lo.percentile(xs, 50) == 2.5  # between the 2nd and 3rd order statistic
    assert lo.percentile(xs, 0) == 1.0 and lo.percentile(xs, 100) == 4.0
    ys = [float(i) for i in range(11)]  # 0..10: p10 is exactly 1, p25 exactly 2.5
    assert lo.percentile(ys, 10) == 1.0 and lo.percentile(ys, 25) == 2.5


def test_periodic_tail_agrees_with_the_probe() -> None:
    """The report's loop definition must not drift from the one the 17-of-34 count was made with."""
    cases = [
        list(range(30)) + [1, 2, 3, 4] * 5,  # period 4
        list(range(30)) + [9, 8, 7] * 4,  # period 3, exactly 4 repetitions
        list(range(30)) + [9, 8, 7] * 3,  # three repetitions: not a loop
        list(range(40)),
        [5] * 8,  # period 1
        [1, 2] * 3 + [3],
    ]
    for ids in cases:
        assert lo.periodic_tail(ids) == lp.periodic_tail(ids), ids
        assert abs(lo.distinct4(ids) - lp.distinct4(ids)) < 1e-12, ids


def test_periodic_onset_is_the_start_of_the_maximal_periodic_suffix() -> None:
    head = [100, 101, 102, 103, 104, 105, 106]
    block = [1, 2, 3, 4]
    assert lo.loop_onset(head + block * 5) == {"kind": "periodic", "onset": 7, "period": 4}
    # a first, partial copy of the block that already fits the period counts as part of the loop
    r = lo.loop_onset(head + [3, 4] + block * 5)
    assert r["period"] == 4 and r["onset"] == 7
    # when the token before the periodic part breaks the period, the onset stops there
    assert lo.loop_onset(head + [9] + block * 5)["onset"] == 8
    # the whole reply periodic: onset 0
    assert lo.loop_onset(block * 6)["onset"] == 0


def test_novelty_onset_when_the_period_is_longer_than_the_probe_looks_for() -> None:
    block = list(range(1000, 1070))  # period 70 > 64: no periodic tail by the probe's definition
    ids = list(range(40)) + block * 4
    assert lo.periodic_tail(ids) is None
    r = lo.loop_onset(ids)
    # 4-grams starting at 40 .. 109 (block, and its wrap into the next copy's first ids) are new; from index 110 on every
    # 4-gram was seen: the last new start is 109, so the onset is 113
    assert r == {"kind": "novelty", "onset": 113, "period": None}, r
    # a reply that ends on a new 4-gram has no onset
    assert lo.loop_onset(list(range(60))) == {"kind": "none", "onset": None, "period": None}
    assert lo.loop_onset([1, 2, 3])["onset"] is None


def _table(name: str, engine: list[int], argmax: list[int], top1: list[float], top2: list[float], rank: list[int]) -> dict:
    n = len(engine)
    return {"name": name, "mode": "none", "emulate_tag": "none", "prompt_len": 5, "n_positions": n, "seconds": 1.0,
            "engine": engine, "argmax": argmax, "top1": top1, "top2": top2, "top2_id": [0] * n,
            "engine_logit": list(top1), "rank": rank}


def test_analyze_table_numbers() -> None:
    # a 16-token reply: 8 distinct ids, then a period-2 loop of 8 tokens (onset 8)
    gen = [10, 11, 12, 13, 14, 15, 16, 17, 1, 2, 1, 2, 1, 2, 1, 2]
    rep = {"generated": gen, "loop": True, "periodic_tail": lp.periodic_tail(gen)}
    n = len(gen)
    am = list(gen)
    am[3] = 99  # a difference BEFORE the onset (the first one): rank 2, margin 0.5
    am[12] = 98  # a difference INSIDE the loop region: rank 3, margin 0.1
    top1 = [5.0] * n
    top2 = [4.0] * n  # margin 1.0 everywhere ...
    top2[3] = 4.5  # ... except position 3: 0.5
    top2[12] = 4.9  # ... and position 12: just under 0.1
    rank = [1] * n
    rank[3] = 2
    rank[12] = 3
    r = lo.analyze_table(rep, _table("x", gen, am, top1, top2, rank))
    assert r["positions"] == 16 and r["match"] == 14 and r["differing"] == 2
    assert abs(r["match_fraction"] - 14 / 16) < 1e-12
    f = r["first_difference"]
    assert f["position"] == 3 and f["rank"] == 2 and abs(f["margin"] - 0.5) < 1e-12
    assert f["engine_token"] == 13 and f["oracle_token"] == 99
    assert r["rank_of_differing"] == {"max": 3, "median": 2.5}
    assert r["rank_1"] == 14 and r["rank_le_2"] == 15
    assert r["differing_margin_lt_0_1"] == 1  # position 12 only (0.5 is not below 0.1)
    assert r["differing_margin_max"] == 0.5
    assert [(d["position"], d["rank"]) for d in r["differences"]] == [(3, 2), (12, 3)]
    assert r["onset"] == {"kind": "periodic", "onset": 8, "period": 2}
    assert r["inside_positions"] == 8 and r["inside_match"] == 7 and r["inside_all_equal"] is False
    # before the onset (positions 0..7): margins 1 x 7 and 0.5 -> median 1.0, p10 at order index 0.7 = 0.5 + 0.5 x 0.7
    b = r["margin_before"]
    assert b["n"] == 8 and b["median"] == 1.0 and abs(b["p10"] - 0.85) < 1e-12 and abs(b["min"] - 0.5) < 1e-12
    i = r["margin_inside"]
    assert i["n"] == 8 and i["median"] == 1.0 and abs(i["min"] - 0.1) < 1e-9
    text = lo.verdict(dict(r, verdict=None))
    assert "diverges at position 3 with margin 0.5" in text and "14 of 16 positions agree" in text and "7 of 8 positions agree" in text, text


def test_analyze_table_exact_agreement_and_no_onset() -> None:
    gen = list(range(40, 80))  # no loop at all
    rep = {"generated": gen, "loop": False, "periodic_tail": None}
    n = len(gen)
    r = lo.analyze_table(rep, _table("c", gen, list(gen), [3.0] * n, [1.0] * n, [1] * n))
    assert r["differing"] == 0 and r["first_difference"] is None and r["match_fraction"] == 1.0
    assert r["differing_margin_max"] is None and r["differences"] == []
    assert r["onset"]["kind"] == "none" and r["inside_positions"] == 0 and r["inside_all_equal"] is None
    assert r["margin_before"]["n"] == n and r["margin_inside"]["n"] == 0 and r["margin_inside"]["median"] is None
    assert lo.verdict(r).endswith("at all 40 positions")


def test_analyze_refuses_a_table_of_other_ids() -> None:
    gen = list(range(20))
    rep = {"generated": gen, "loop": False, "periodic_tail": None}
    tb = _table("c", [t + 1 for t in gen], list(gen), [1.0] * 20, [0.0] * 20, [1] * 20)
    try:
        lo.analyze_table(rep, tb)
    except SystemExit:
        return
    raise AssertionError("a table whose engine ids differ from the stored reply must be refused")


def test_freerun_report() -> None:
    head = list(range(100, 120))
    engine = head + [1, 2, 3] * 10
    # the oracle's own continuation takes another token at index 7 and then loops with period 2
    free = head[:7] + [555] + head[8:12] + [7, 8] * 12
    r = lo.freerun_report(engine, free)
    assert r["tokens"] == len(free) and r["first_difference"] == 7 and r["same_as_engine_tokens"] == 7
    assert r["periodic_tail"] == 2 and r["onset"]["kind"] == "periodic" and r["onset"]["onset"] == 12
    assert r["engine_periodic_tail_same_period"] is False  # the engine's prefix of that length has period 3
    # identical over the shorter length: no difference, and the same loop in the engine's prefix of the same length
    same = lo.freerun_report(engine, engine[:40])
    assert same["first_difference"] is None and same["same_as_engine_tokens"] == 40
    assert same["periodic_tail"] == 3 and same["engine_periodic_tail_same_period"] is True


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    tests.sort(key=lambda t: t[1].__code__.co_firstlineno)
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", file=sys.stderr)
        else:
            passed += 1
            print(f"ok   {name}")
    print(f"test_loop_oracle: {passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
