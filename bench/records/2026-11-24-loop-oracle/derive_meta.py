#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes analysis.json, summary.md and meta.json of this record from raw/: every number comes from the oracle's per-position tables
(raw/tables/NAME.MODE.json) and the engine's stored replies (raw/replies-subset.json, a copy of the chosen entries of the final loop
probe's loop-text.json); none is typed. The arithmetic is scripts/loop_oracle.py's analyze_table (unit-tested by tests/test_loop_oracle.py).

    python3 derive_meta.py
"""
import hashlib, json, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
recipe = here.parents[2]
raw = here / "raw"
sys.path.insert(0, str(recipe / "scripts"))
import loop_oracle as lo  # noqa: E402

SOURCE = recipe / "bench/records/2026-11-23-final-loop-probe/raw/g-loop.d/loop-text.json"
engine_dir = Path.home() / "projects/rexl3-inkling2-loop"
PIN = "59d08a9c5e9f9d3ce96ed9d2353c68b70169cc1a"


def git(*a, c):
    return subprocess.run(["git", "-C", str(c), *a], capture_output=True, text=True, check=True).stdout.strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


env = json.loads((raw / "env.json").read_text())
subset = json.loads((raw / "replies-subset.json").read_text())
src = json.loads(SOURCE.read_text())
# the subset is a verbatim copy of the final probe's replies (checked here, not assumed)
for n, r in subset["replies"].items():
    if src["replies"][n] != r:
        sys.exit(f"{n}: replies-subset.json differs from {SOURCE.name}")
plan = json.loads((raw / "plan.json").read_text())  # {"names": [...], "modes": [...], "controls": [...]}

rows = []
for fn in sorted((raw / "tables").glob("*.json")):
    tb = json.loads(fn.read_text())
    rows.append(lo.analyze_table(subset["replies"][tb["name"]], tb))
for r in rows:
    r["verdict"] = lo.verdict(r)
order = {n: i for i, n in enumerate(plan["names"])}
rows.sort(key=lambda r: (order[r["name"]], plan["modes"].index(r["mode"])))
have = {(r["name"], r["mode"]) for r in rows}
missing = [(n, m) for n, ms in plan["planned"].items() for m in ms if (n, m) not in have]
if missing:
    sys.exit(f"planned tables missing: {missing}")
free = []
for fn in sorted((raw / "freerun").glob("*.json")) if (raw / "freerun").is_dir() else []:
    t = json.loads(fn.read_text())
    if t["engine"] != subset["replies"][t["name"]]["generated"][: t["new_tokens"]]:
        sys.exit(f"{fn.name}: the engine ids are not the stored reply's")
    rep = lo.freerun_report(t["engine"], t["generated"])
    mg = [t["top1"][i] - t["top2"][i] for i in range(len(t["generated"]))]
    free.append(dict(rep, name=t["name"], mode=t["mode"], seconds=t["seconds"], margin=lo.stats(mg),
                     engine_periodic_tail=lo.periodic_tail(t["engine"]), engine_onset=lo.loop_onset(t["engine"]),
                     engine_distinct4=lo.distinct4(t["engine"]),
                     loop_by_probe_oracle=lo.distinct4(t["generated"]) < 0.5 or lo.periodic_tail(t["generated"]) is not None,
                     loop_by_probe_engine_prefix=lo.distinct4(t["engine"]) < 0.5 or lo.periodic_tail(t["engine"]) is not None))
(here / "analysis.json").write_text(json.dumps({"rows": rows, "freerun": free}, indent=1) + "\n")


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


L = []
L.append("| reply | kind | mode | positions | oracle argmax == engine | first difference (position: margin, rank) | onset (kind, period) | margin before: median / p10 (n) | margin inside: median / p10 (n) | argmax == engine over the whole loop region |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    fd = r["first_difference"]
    fds = "none" if fd is None else f"{fd['position']}: {fd['margin']:.3g}, {fd['rank']}"
    on = r["onset"]
    ons = "none" if on["onset"] is None else f"{on['onset']} ({on['kind']}{', p=' + str(on['period']) if on['period'] else ''})"
    kind = ("control" if r["name"] in plan["controls"] else "loop") + (", core" if r["name"] in plan["core"] else "")
    b, i = r["margin_before"], r["margin_inside"]
    ins = "n/a" if r["inside_all_equal"] is None else (f"yes ({r['inside_positions']}/{r['inside_positions']})" if r["inside_all_equal"] else f"no ({r['inside_match']}/{r['inside_positions']})")
    L.append(f"| {r['name']} | {kind} | {r['mode']} | {r['positions']} | {r['match']} ({r['match_fraction']*100:.2f}%) | {fds} | {ons} | "
             f"{f(b['median'])} / {f(b['p10'])} ({b['n']}) | {f(i['median'])} / {f(i['p10'])} ({i['n']}) | {ins} |")
L.append("")
for r in rows:
    L.append(f"- {r['verdict']}")
if free:
    L.append("")
    L.append("| free run (the oracle's own greedy tokens) | mode | tokens | first token that differs from the engine's | oracle periodic tail | engine periodic tail (same tokens) | oracle onset | engine onset (same tokens) | oracle distinct-4 | engine distinct-4 (same tokens) | probe's loop test: oracle / engine | oracle margin median / p10 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in free:
        on = x["onset"]
        L.append(f"| {x['name']} | {x['mode']} | {x['tokens']} | {x['first_difference']} | {x['periodic_tail'] or 'none'} | {x['engine_periodic_tail'] or 'none'} | "
                 f"{on['kind']} {on['onset']}{', p=' + str(on['period']) if on['period'] else ''} | "
                 f"{x['engine_onset']['kind']} {x['engine_onset']['onset']}{', p=' + str(x['engine_onset']['period']) if x['engine_onset']['period'] else ''} | "
                 f"{x['distinct4']:.3f} | {x['engine_distinct4']:.3f} | {'loop' if x['loop_by_probe_oracle'] else 'no loop'} / {'loop' if x['loop_by_probe_engine_prefix'] else 'no loop'} | "
                 f"{f(x['margin']['median'])} / {f(x['margin']['p10'])} |")
(here / "summary.md").write_text("\n".join(L) + "\n")

metrics = {"replies": len({r["name"] for r in rows}), "tables": len(rows),
           "positions_total": sum(r["positions"] for r in rows),
           "forward_seconds_total": round(sum(r["forward_seconds"] for r in rows), 1)}
for r in rows:
    k = f"{r['name']}_{r['mode'].replace('+', '_')}"
    metrics[f"{k}_positions"] = r["positions"]
    metrics[f"{k}_match"] = r["match"]
    metrics[f"{k}_match_fraction"] = round(r["match_fraction"], 6)
    fd = r["first_difference"]
    if fd is not None:
        metrics[f"{k}_first_diff_position"] = fd["position"]
        metrics[f"{k}_first_diff_margin"] = round(fd["margin"], 6)
        metrics[f"{k}_first_diff_rank"] = fd["rank"]
    on = r["onset"]["onset"]
    if on is not None:
        metrics[f"{k}_onset"] = on
    for part in ("before", "inside"):
        s = r[f"margin_{part}"]
        if s["n"]:
            metrics[f"{k}_margin_{part}_median"] = round(s["median"], 6)
            metrics[f"{k}_margin_{part}_p10"] = round(s["p10"], 6)
        metrics[f"{k}_margin_{part}_n"] = s["n"]
    if r["inside_all_equal"] is not None:
        metrics[f"{k}_inside_match"] = r["inside_match"]
        metrics[f"{k}_inside_positions"] = r["inside_positions"]
for x in free:
    k = f"freerun_{x['name']}_{x['mode'].replace('+', '_')}"
    metrics[f"{k}_tokens"] = x["tokens"]
    metrics[f"{k}_same_as_engine_tokens"] = x["same_as_engine_tokens"]
    metrics[f"{k}_periodic_tail"] = x["periodic_tail"] or 0
    metrics[f"{k}_distinct4"] = round(x["distinct4"], 6)
    metrics[f"{k}_engine_prefix_distinct4"] = round(x["engine_distinct4"], 6)
    metrics[f"{k}_loop_by_probe"] = int(x["loop_by_probe_oracle"])
    metrics[f"{k}_engine_prefix_loop_by_probe"] = int(x["loop_by_probe_engine_prefix"])
    metrics[f"{k}_seconds"] = x["seconds"]
loops = [r for r in rows if r["loop"]]
tables = {(t["name"], t["mode"]): t for t in (json.loads(p.read_text()) for p in (raw / "tables").glob("*.json"))}
for mode in plan["modes"]:
    m = mode.replace("+", "_")
    mr = [r for r in rows if r["mode"] == mode]
    sel = [r for r in loops if r["mode"] == mode]
    cr = [r for r in mr if r["name"] in plan["controls"]]
    metrics[f"{m}_positions_all"] = sum(r["positions"] for r in mr)
    metrics[f"{m}_differing_all"] = sum(r["differing"] for r in mr)
    metrics[f"{m}_differing_margin_max_all"] = round(max(r["differing_margin_max"] or 0.0 for r in mr), 6)
    metrics[f"{m}_differing_rank_max_all"] = max(r["rank_of_differing"]["max"] or 1 for r in mr)
    metrics[f"{m}_differing_rank2_all"] = sum(1 for r in mr for d in r["differences"] if d["rank"] == 2)
    metrics[f"loops_{m}"] = len(sel)
    metrics[f"loops_{m}_all_positions_equal"] = sum(1 for r in sel if r["differing"] == 0)
    metrics[f"loops_{m}_positions"] = sum(r["positions"] for r in sel)
    metrics[f"loops_{m}_match"] = sum(r["match"] for r in sel)
    metrics[f"differing_margin_lt_0_25_{m}"] = sum(1 for r in mr for d in r["differences"] if d["margin"] < 0.25)
    metrics[f"loops_{m}_with_onset"] = sum(1 for r in sel if r["onset"]["onset"] is not None)
    metrics[f"loops_{m}_inside_positions"] = sum(r["inside_positions"] for r in sel)
    metrics[f"loops_{m}_inside_match"] = sum(r["inside_match"] for r in sel)
    metrics[f"loops_{m}_inside_all_equal"] = sum(1 for r in sel if r["inside_all_equal"])
    ins = [r["margin_inside"] for r in sel if r["margin_inside"]["n"]]
    metrics[f"loops_{m}_inside_margin_min"] = round(min(x["min"] for x in ins), 6)
    metrics[f"loops_{m}_inside_p10_min_over_replies_n50"] = round(min(x["p10"] for x in ins if x["n"] >= 50), 6)
    metrics[f"loops_{m}_inside_median_min_over_replies_n50"] = round(min(x["median"] for x in ins if x["n"] >= 50), 6)
    metrics[f"loops_{m}_replies_inside_median_below_before_median"] = sum(
        1 for r in sel if r["margin_inside"]["n"] and r["margin_before"]["n"] and r["margin_inside"]["median"] < r["margin_before"]["median"])
    metrics[f"controls_{m}_positions"] = sum(r["positions"] for r in cr)
    metrics[f"controls_{m}_match"] = sum(r["match"] for r in cr)
    # margins pooled over the loop replies that have an onset above 0: before it and inside the loop region
    pb, pi = [], []
    for r in sel:
        on = r["onset"]["onset"]
        if on:
            t = tables[(r["name"], mode)]
            mg = [t["top1"][i] - t["top2"][i] for i in range(t["n_positions"])]
            pb += mg[:on]
            pi += mg[on:]
    metrics[f"loops_{m}_pooled_margin_before_n"] = len(pb)
    metrics[f"loops_{m}_pooled_margin_before_median"] = round(lo.percentile(pb, 50), 6)
    metrics[f"loops_{m}_pooled_margin_before_p10"] = round(lo.percentile(pb, 10), 6)
    metrics[f"loops_{m}_pooled_margin_inside_n"] = len(pi)
    metrics[f"loops_{m}_pooled_margin_inside_median"] = round(lo.percentile(pi, 50), 6)
    metrics[f"loops_{m}_pooled_margin_inside_p10"] = round(lo.percentile(pi, 10), 6)

meta = {
    "name": here.name.split("-", 3)[3],
    "gate": "loop-oracle",
    "date": here.name[:10],
    "result": "pass",
    "node": "node-4",
    "recipe": {"base_commit": git("rev-parse", "autoresearch/session-20261122", c=recipe)},
    "pack": env["pack"],
    "engine": {"commit": PIN, "pinned_commit": PIN, "dirty": bool(git("status", "--porcelain", c=engine_dir)), "lab_build": False,
               "version": "not run here: the replies are those of record 2026-11-23-final-loop-probe (engine at the pin); the oracle is CPU only"},
    "oracle": env["oracle"],
    "source_replies": {"record": "2026-11-23-final-loop-probe", "file": "raw/g-loop.d/loop-text.json", "sha256": sha(SOURCE)},
    "tests": [{"bin": "scripts/loop_oracle.py run", "filter": "one teacher-forced forward per (reply, mode); the pack tokenizer's prompt length equals the stored prompt_len (asserted by the run)",
               "passed": len(rows), "failed": 0}],
    "metrics": metrics,
    "plan": plan,
    "commands": env["commands"],
    "notes": "result `pass` means every planned (reply, mode) table exists, is the stored reply's ids and was computed with a prompt whose token count equals the stored prompt_len; it says nothing about the verdicts, which are in README.md and analysis.json. Generated by derive_meta.py.",
}
(here / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps({k: v for k, v in metrics.items() if k.startswith(("loops", "replies", "tables", "positions", "none_", "engine_", "controls"))}, indent=0))
print("\n".join(L))
