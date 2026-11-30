#!/usr/bin/env python3
"""Derive a wide-slots record's SPEC.json from its raw/ outputs (no number is typed by hand).

  derive_meta.py RECORD_DIR [--gate GATE]

Reads what run-fill.sh saved (raw/start.out, raw/status-ready.txt, raw/memwatch.txt, raw/conc-fill-wave-<N>{,-pass2}
.{json,out,err}, raw/bench-check.out) and writes RECORD_DIR/SPEC.json for bench/tools/finalize_record.py.

conc_fill.py's gate decides what is a number: active_sequences + prefilling_sequences == N in >= 95 % of the sampled
window, queue_depth 0 in it, round width >= 0.9 N (relative), and every concurrent reply equal to its solo reply. Rates
come only from a pass whose gate passed; a refused pass contributes its gate metrics (and no rate) to the record. A
profile both of whose passes refused gets a failing record: the gate numbers and the tool's refusal, no rate. Exits 1
when the result is not a pass.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PLAN = re.compile(r"event=inkling2_loop_plan (.*)")
WAVE = re.compile(r"^conc-fill-wave-(\d+)(-pass2)?\.json$")


def need(path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"derive_meta: {path} is missing")
    return path.read_text(errors="replace")


def verdict(path: Path, name: str) -> int:
    text = need(path)
    if re.search(rf"^PASS {re.escape(name)}$", text, re.M):
        return 1
    if re.search(rf"^FAIL {re.escape(name)}$", text, re.M):
        return 0
    raise SystemExit(f"derive_meta: {path} has neither PASS nor FAIL for {name}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    d = Path(argv[1])
    gate_name = argv[argv.index("--gate") + 1] if "--gate" in argv else "wide-slots"
    raw = d / "raw"
    n = int(re.match(r".*-wide-slots-(\d+)$", d.name).group(1))
    p = f"wide{n}"

    start = need(raw / "start.out")
    if "start rc=0" not in start:
        raise SystemExit("derive_meta: the boot did not succeed; write the failure record by hand with the log tail")
    plan = PLAN.search(start)
    if not plan:
        raise SystemExit("derive_meta: no event=inkling2_loop_plan line in raw/start.out")
    fields = dict(kv.split("=", 1) for kv in plan.group(1).split() if "=" in kv)
    m: dict[str, float] = {f"{p}_boot_s": float(re.search(r"^boot_s=(\d+)$", start, re.M).group(1))}
    for k in ("slots", "max_context", "kv_tokens", "kv_gib", "lanes_at_max_context", "prefix_entries", "prefix_gib",
              "prefix_reach_tokens", "spare_gib", "weights_gib", "state_mib_per_slot"):
        m[f"{p}_{'window' if k == 'max_context' else k}"] = float(fields[k])
    if m[f"{p}_slots"] != n or m[f"{p}_lanes_at_max_context"] != n:
        raise SystemExit(f"derive_meta: the capacity line says slots={m[f'{p}_slots']} "
                         f"lanes={m[f'{p}_lanes_at_max_context']}, the record is wide{n}")
    if m[f"{p}_kv_tokens"] != m[f"{p}_slots"] * m[f"{p}_window"]:
        raise SystemExit("derive_meta: kv_tokens is not slots x window")

    ready = need(raw / "status-ready.txt")
    m[f"{p}_avail_ready_mib"] = float(re.search(r"MemAvailable (\d+) MiB now", ready).group(1))
    gpu = re.search(r"processes: .*?, (\d+) MiB", ready)
    if gpu:
        m[f"{p}_gpu_ready_mib"] = float(gpu.group(1))
    watch = need(raw / "memwatch.txt")
    for k in ("window_min_mib", "loading_min_mib", "ready_min_mib", "min_mib"):
        mm = re.search(rf"(?:^|\s){k}=(-?\d+)", watch)   # not the tail of loading_min_mib/ready_min_mib
        if mm and int(mm.group(1)) >= 0:                 # -1: the guard had not sampled that stage yet
            m[f"{p}_guard_{k}"] = float(mm.group(1))
    m[f"{p}_guard_headroom_mib"] = round(m[f"{p}_guard_min_mib"] - 8 * 1024, 1)

    passes = []
    for f in sorted(raw.glob("conc-fill-wave-*.json")):
        w = WAVE.match(f.name)
        if not w or int(w.group(1)) != n:
            continue
        tag = "pass2" if w.group(2) else "pass1"
        fill = json.loads(f.read_text())
        err = need(f.with_suffix(".err"))
        exact = 0 if "concurrent != solo" in err else 1
        ok = int(bool(fill.get("gate_ok")) and exact != 0)
        g = fill["gate"]
        passes.append({"tag": tag, "fill": fill, "gate": g, "ok": ok, "exact": exact,
                       "rc": int(re.search(r"conc_fill rc=(\d+)", need(f.with_suffix(".out"))).group(1))})
        m[f"{p}_{tag}_gate_ok"] = ok
        m[f"{p}_{tag}_frac_active_full"] = g["frac_active_full"]
        m[f"{p}_{tag}_active_min"] = g["active_min"]
        m[f"{p}_{tag}_queue_max"] = g["queue_max"]
        m[f"{p}_{tag}_samples"] = g["samples"]
        if g["round_fill_ratio"] is not None:
            m[f"{p}_{tag}_round_fill_ratio"] = g["round_fill_ratio"]
        if g["streams_per_round"] is not None:
            m[f"{p}_{tag}_streams_per_round"] = g["streams_per_round"]
    passes.sort(key=lambda x: x["tag"])     # pass1 first: it is the primary measurement when it passes
    if not passes:
        raise SystemExit("derive_meta: no conc-fill-wave-<N>.json")
    m[f"{p}_fill_passes"] = len(passes)
    m[f"{p}_fill_passes_ok"] = sum(x["ok"] for x in passes)
    m[f"{p}_fill_exact"] = int(all(x["exact"] for x in passes))

    primary = next((x for x in passes if x["ok"]), None)
    rates: dict[str, float] = {}
    if primary:
        f = primary["fill"]
        for k in ("span_s", "steady_window_s", "span_tok_s", "steady_tok_s", "per_stream_tok_s"):
            rates[f"{p}_{k}"] = f[k]
        m.update(rates)
        m[f"{p}_fill_requests"] = f["requests"]
        for x in passes:
            if x is not primary and x["ok"]:
                for k in ("span_tok_s", "steady_tok_s", "per_stream_tok_s"):
                    m[f"{p}_{x['tag']}_{k}"] = x["fill"][k]

    tests: list[dict] = [{"bin": "inkling2mini.sh",
                          "filter": f"{p}: boot at the pin (profile={p}, SPEC=dspark PREFIX_CACHE=on VISION=on)",
                          "passed": 1, "failed": 0}]
    tests.append({"bin": "bench/tools/conc_fill.py",
                  "filter": f"--streams {n} --wave --tokens 512: occupancy >= 95 %, queue 0, round width >= 0.9 N, replies equal solo",
                  "passed": 1 if primary else 0, "failed": 0 if primary else 1})
    check = raw / "bench-check.out"
    cok = verdict(check, "capacity") & verdict(check, "memory")
    tests.append({"bin": "inkling2mini.sh", "filter": "bench check (capacity line against the profile, guard above its floor)",
                  "passed": cok, "failed": 1 - cok})
    result = "pass" if (primary and cok) else "fail"

    notes = (f"{p}: {n} lanes x {int(m[f'{p}_window'])} tokens on the bootstrap KV pool "
             f"({int(m[f'{p}_kv_tokens'])} tokens, {m[f'{p}_kv_gib']:.2f} GiB int8 + drafter plane), pinned engine "
             f"59d08a9c, node-2, GPU capped at 2,200 MHz, fresh boot, the guard armed, two wave passes. ")
    if primary:
        notes += (f"A wave of {n} requests filled the engine: active_sequences + prefilling_sequences == {n} in "
                  f"{primary['gate']['frac_active_full']:.0%} of {primary['gate']['samples']} samples from the first full "
                  f"sample to the steady end, queue_depth 0 throughout, round width "
                  f"{primary['gate']['round_fill_ratio']:.4f} N, and every concurrent reply equal to its solo reply. "
                  f"Rate ({primary['tag']}): {primary['fill']['span_tok_s']} tok/s over the span, "
                  f"{primary['fill']['steady_tok_s']} steady, {primary['fill']['per_stream_tok_s']} per stream.")
        for x in passes:
            if x is primary:
                continue
            if x["ok"]:
                notes += (f" {x['tag']} also passed the gate: {x['fill']['span_tok_s']} tok/s over the span, "
                          f"{x['fill']['steady_tok_s']} steady, {x['fill']['per_stream_tok_s']} per stream.")
            else:
                notes += (f" {x['tag']} was lawfully refused by the same gate (gate_ok 0, "
                          f"round_fill_ratio {x['gate']['round_fill_ratio']}, active_min {x['gate']['active_min']}, "
                          f"queue_max {x['gate']['queue_max']}); its rate is not published.")
    else:
        notes += ("No pass filled the engine: " + "; ".join(
            f"pass {x['tag']} gate_ok 0, round_fill_ratio {x['gate']['round_fill_ratio']}, active_min "
            f"{x['gate']['active_min']}, queue_max {x['gate']['queue_max']}" for x in passes)
            + ". No rate is published; the samples and the tool's refusal are in raw/.")
    spec = {
        "gate": gate_name,
        "result": result,
        "tests": tests,
        "metrics": {k: m[k] for k in sorted(m)},
        "commands": [
            f"NODES=<node> PROFILE={p} ./inkling2mini.sh start   ({int(m[f'{p}_boot_s'])} s)",
            f"python3 bench/tools/conc_fill.py --url <api> --model inkling-2-mini-1x-dgx-spark --streams {n} --wave "
            f"--tokens 512 --out raw/conc-fill-wave-{n}.json   (then -pass2)",
            f"NODES=<node> PROFILE={p} ./inkling2mini.sh bench check; memwatch report; stop",
        ],
        "notes": notes,
    }
    (d / "SPEC.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"derive_meta: {d}/SPEC.json, gate {gate_name}, result {result}, "
          f"passes {[x['ok'] for x in passes]}, {len(m)} metrics, "
          f"tests {sum(t['passed'] for t in tests)} passed / {sum(t['failed'] for t in tests)} failed")
    return 0 if result == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
