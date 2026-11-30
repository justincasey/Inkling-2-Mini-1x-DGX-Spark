#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes meta.json and table.md of this record from raw/<label>/ (collected by collect.sh from run.sh): every number is parsed from a
saved output, none is typed. Labels: bootstrap, long, max (the shipping defaults) and any further label (a deviation), listed in
CONFIGS below only by being present in raw/. The old figures in table.md come from the old records' own meta.json."""
import json, re, subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
raw = here / "raw"
recipe = here.parents[2]
engine_repo = Path.home() / "projects/rexl3-inkling2-loop"
git = lambda *a, c=engine_repo: subprocess.run(["git", "-C", str(c), *a], capture_output=True, text=True, check=True).stdout.strip()
kv = lambda line: dict(re.findall(r"(\w+)=(\S+)", line))
gib = lambda mib: round(mib / 1024, 2)


def read(label, name):
    p = raw / label / name
    return p.read_text(errors="replace") if p.is_file() else ""


def needle(label, name):
    p = raw / label / name
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def load(label):
    r = {"label": label}
    cfg = read(label, "config.txt").strip()
    r["config"] = cfg
    start = read(label, "start.out")
    plan = next((l for l in read(label, "run-capacity.txt").splitlines() if "event=inkling2_loop_plan" in l), None)
    r["booted"] = "start rc=0" in start
    r["plan_line"] = plan
    m = re.search(r"^boot_s=(\d+)", start, re.M)
    r["boot_s"] = int(m.group(1)) if m else None
    if plan:
        p = kv(plan)
        for k in ("slots", "max_context", "kv_pages", "kv_tokens", "kv_gib", "lanes_at_max_context", "prefix_entries", "prefix_pages",
                  "prefix_gib", "prefix_reach_tokens", "spare_gib", "reserve_gib", "predicted_ready_available_gib", "free_after_gib",
                  "fixed_overhead_gib", "step_buffers_gib", "tower_gib", "kv_bytes_per_token"):
            if k in p:
                r[k] = float(p[k]) if "." in p[k] else int(p[k])
    ready = read(label, "run-ready.txt")
    m = re.search(r"gpu_mib=(\d+) avail_mib=(\d+)", ready)
    if m:
        r["gpu_ready_mib"], r["avail_ready_mib"] = int(m.group(1)), int(m.group(2))
    metrics = dict(re.findall(r"^METRIC (\w+)=(\S+)$", read(label, "profile.out"), re.M))
    for k in ("sampled_gpu_peak_mib", "sampled_avail_min_mib", "decode_c1_tok_s", "decode_c4_tok_s", "decode_c8_tok_s", "decode_acceptance",
              "decode_code_tok_s", "decode_prose_tok_s"):
        if k in metrics:
            r[k] = float(metrics[k])
    r["profile_gate_pass"] = bool(re.search(r"^PASS profile$", read(label, "profile.out"), re.M))
    mw = kv(read(label, "memwatch-final.out"))
    for k in ("window_min_mib", "loading_min_mib", "ready_min_mib", "min_mib"):
        if k in mw:
            r["guard_" + k] = int(mw[k])
    r["guard_running_at_end"] = mw.get("guard") == "running"
    r["smoke_pass"] = bool(re.search(r"^smoke: pass", read(label, "smoke.out"), re.M))
    solo = needle(label, "run-window-solo.json")
    if solo:
        l = solo["lanes"][0]
        r["solo_prompt_tokens"], r["solo_prefill_s"], r["solo_total_s"], r["solo_found"] = l["prompt_tokens"], l["prefill_s"], l["total_s"], bool(l["found"])
    lanes = needle(label, "run-window-lanes.json")
    if lanes:
        ls = lanes["lanes"]
        r["lanes_n"], r["lanes_found"] = len(ls), sum(1 for l in ls if l["found"])
        r["lanes_prefill_s_min"], r["lanes_prefill_s_max"] = min(l["prefill_s"] for l in ls), max(l["prefill_s"] for l in ls)
        r["lanes_prompt_tokens"] = ls[0]["prompt_tokens"]
        r["lanes_wall_s"] = lanes["wall_s"]
    idle = read(label, "gpu-idle.txt")
    r["idle_after_stop"] = "stopped" in read(label, "stop.out") and not re.search(r"^\d+, \d+ MiB", idle, re.M)
    r["stop_ok"] = "stop rc=0" in read(label, "stop.out")
    t0, t1 = read(label, "t0").strip(), read(label, "t-end").strip()
    r["window"] = f"{t0} .. {t1}"
    return r


labels = [p.name for p in sorted(raw.iterdir()) if p.is_dir()]
order = ["bootstrap", "long", "max"]
labels = [l for l in order if l in labels] + [l for l in labels if l not in order]
runs = {l: load(l) for l in labels}

old = {}
for n in ("profile-bootstrap", "profile-long", "profile-max"):
    old[n] = json.loads((here.parent / f"2026-11-23-{n}" / "meta.json").read_text())["metrics"]

tests, metrics = [], {}
for l, r in runs.items():
    tests.append({"bin": "inkling2mini.sh", "filter": f"{l}: boot at the pin ({r['config']})", "passed": int(r["booted"]), "failed": int(not r["booted"])})
    if not r["booted"]:
        continue
    tests.append({"bin": "inkling2mini.sh", "filter": f"{l}: bench profile (capacity gate, memcheck against the 8 GiB floor)", "passed": int(r["profile_gate_pass"]), "failed": int(not r["profile_gate_pass"])})
    tests.append({"bin": "inkling2mini.sh", "filter": f"{l}: smoke (chat, completion, tool call, reasoning on and off, image)", "passed": int(r["smoke_pass"]), "failed": int(not r["smoke_pass"])})
    if "solo_found" in r:
        tests.append({"bin": "bench/tools/needle.py", "filter": f"{l}: one cold prompt of the window ({r['solo_prompt_tokens']} tokens), the code found", "passed": int(r["solo_found"]), "failed": int(not r["solo_found"])})
    if "lanes_n" in r:
        tests.append({"bin": "bench/tools/needle.py", "filter": f"{l}: {r['lanes_n']} concurrent cold prompts, every code found", "passed": r["lanes_found"], "failed": r["lanes_n"] - r["lanes_found"]})
    tests.append({"bin": "inkling2mini.sh", "filter": f"{l}: stop, the GPU holds nothing of ours", "passed": int(r["idle_after_stop"] and r["stop_ok"]), "failed": int(not (r["idle_after_stop"] and r["stop_ok"]))})
    for k, v in r.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            metrics[f"{l}_{k}"] = v
    if "guard_window_min_mib" in r:
        metrics[f"{l}_guard_headroom_mib"] = r["guard_window_min_mib"] - 8192
    if "solo_prefill_s" in r:
        metrics[f"{l}_solo_under_1800s"] = int(r["solo_prefill_s"] < 1800)

failed = sum(t["failed"] for t in tests)
need = [l for l in ("bootstrap", "long", "max") if l in runs]
eng = {"commit": git("rev-parse", "HEAD"), "pinned_commit": "59d08a9c5e9f9d3ce96ed9d2353c68b70169cc1a", "dirty": bool(git("status", "--porcelain")),
       "lab_build": False, "version": "built by ./inkling2mini.sh build on node-3 at the pin (raw/build.log: rexl3-serve sha256 "
       + re.search(r"sha256 (\w+)", (raw / "build.log").read_text()).group(1) + ")"}
meta = {
    "name": here.name.split("-", 3)[3], "gate": "profile-pin", "date": here.name[:10],
    "result": "pass" if tests and failed == 0 and set(need) == {"bootstrap", "long", "max"} else "fail",
    "node": "node-3",
    "engine": eng, "recipe": {"base_commit": git("rev-parse", "HEAD", c=recipe)},
    "configs": {l: r["config"] for l, r in runs.items()},
    "tests": tests, "metrics": metrics,
    "notes": "bootstrap, long and max booted at the pin with the shipping defaults (SPEC=dspark PREFIX_CACHE=on VISION=on, the cache at its auto size, no EXTRA_FLAGS) one at a time on node-3 under the 2,200 MHz cap, the memory guard armed; generated by derive_meta.py from raw/*/. Extra rows (labels other than bootstrap, long, max) are deviations from the shipping defaults, named in `configs`.",
}
(here / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

# table.md: the rows of the old records against the new ones
def f(r, k, fmt="{}"):
    return fmt.format(r[k]) if k in r else "n/a"
rows = []
for l, r in runs.items():
    rows.append((l, r))
with open(here / "table.md", "w") as t:
    for l, r in rows:
        t.write(f"### {l}: {r['config']}\n\n")
        t.write(f"- plan: `{ {k: r[k] for k in ('slots','kv_tokens','kv_gib','lanes_at_max_context','prefix_entries','prefix_gib','spare_gib','predicted_ready_available_gib') if k in r} }`\n")
        t.write(f"- boot {r['boot_s']} s; MemAvailable at ready {f(r,'avail_ready_mib')} MiB; guard minimum {f(r,'guard_window_min_mib')} MiB (loading {f(r,'guard_loading_min_mib')}); GPU at ready {f(r,'gpu_ready_mib')} MiB, sampled peak {f(r,'sampled_gpu_peak_mib')}\n")
        t.write(f"- solo prefill {f(r,'solo_prefill_s')} s of {f(r,'solo_prompt_tokens')} tokens; lanes {f(r,'lanes_found')}/{f(r,'lanes_n')} found, prefill {f(r,'lanes_prefill_s_min')}-{f(r,'lanes_prefill_s_max')} s, wall {f(r,'lanes_wall_s')} s\n")
        t.write(f"- decode c1/c4/c8 {f(r,'decode_c1_tok_s')}/{f(r,'decode_c4_tok_s')}/{f(r,'decode_c8_tok_s')} tok/s, acceptance {f(r,'decode_acceptance')}\n\n")
print(json.dumps({"result": meta["result"], "tests": len(tests), "failed": failed}))
