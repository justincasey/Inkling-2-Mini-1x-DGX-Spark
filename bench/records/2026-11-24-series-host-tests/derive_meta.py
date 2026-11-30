#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes meta.json and summary.md of this record from the saved outputs in raw/: every number comes from a raw line, none is typed.

summary.md holds the two tables that docs/ENGINE_EXPORT.md quotes (between marker comments), generated, never edited by hand.
"""
import json
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
raw = here / "raw"
RES = re.compile(r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;")


def read(name: str) -> str:
    return (raw / name).read_text(errors="replace")


def counts(line: str):
    m = RES.search(line)
    return None if not m else {"passed": int(m.group(2)), "failed": int(m.group(3)), "ignored": int(m.group(4))}


def cell(c) -> str:
    if c is None:
        return "did not run (no `test result` line)"
    s = f"{c['passed']} passed, {c['failed']} failed"
    return s + (f", {c['ignored']} ignored" if c["ignored"] else "")


# 1. lib tests, cargo check, and every added target
lib = {}
for ln in read("lib-and-check.txt").splitlines():
    cmd, _, res = ln.partition("\t")
    lib[cmd] = res
need = ["gb-model --lib inkling2", "gb-model --lib families::inkling2::", "gb-model --lib families::inkling2_loop::", "cargo check -p gb-model -p gb-cuda --lib"]
for k in need:
    if k not in lib:
        sys.exit(f"lib-and-check.txt: no line for {k!r}")
targets, order = {}, []
for ln in read("targets.txt").splitlines():
    p = ln.split("\t")
    if len(p) < 3:
        sys.exit(f"targets.txt: bad line {ln!r}")
    key = (p[0], p[1])
    if key not in targets:
        targets[key] = {"counts": None, "failing": []}
        order.append(key)
    if p[2] == "FAILED":
        targets[key]["failing"].append(p[3])
    else:
        targets[key]["counts"] = counts(p[2])
order.sort()   # the shell's sort depends on the locale; the table must not

# 1b. the passes of the added targets that announced an early return (`not run`, a skip), per target; and the same for the lib passes of the Inkling filters
target_early = {}
for ln in read("targets-notrun.txt").splitlines():
    p = ln.split("\t", 2)
    if len(p) != 3 or " ... " not in p[2]:
        sys.exit(f"targets-notrun.txt: bad line {ln!r}")
    name_, _, why_ = p[2].partition(" ... ")
    target_early.setdefault((p[0], p[1]), []).append({"test": name_, "why": why_})
for key_, rows_ in target_early.items():
    t_ = targets.get(key_)
    if t_ is None or t_["counts"] is None or len(rows_) > t_["counts"]["passed"]:
        sys.exit(f"targets-notrun.txt: {key_} announces {len(rows_)} early returns, more than its passes")
lib_model_early = [ln.partition(" ... ")[0] for ln in read("lib-gb-model-notrun.txt").splitlines()]


def with_early(text: str, n: int) -> str:
    return text + (f" ({n} of the passes returned early)" if n else "")

rows = ["| command (`REXL3_NO_CUDA=1`, `--locked`) | result |", "|---|---|"]
rows.append("| `cargo test -p gb-model --lib inkling2` | %s (`families::inkling2::`: %s; `families::inkling2_loop::`: %s) |" % (
    with_early(cell(counts(lib[need[0]])), sum("inkling2" in n for n in lib_model_early)),
    with_early(cell(counts(lib[need[1]])), sum(n.startswith("families::inkling2::") for n in lib_model_early)),
    with_early(cell(counts(lib[need[2]])), sum(n.startswith("families::inkling2_loop::") for n in lib_model_early))))
rows.append("| `cargo check -p gb-model -p gb-cuda --lib` | %s |" % lib[need[3]])
target_rows = []
for crate, stem in order:
    t = targets[(crate, stem)]
    c = with_early(cell(t["counts"]), len(target_early.get((crate, stem), [])))
    if t["failing"]:
        c += ": **FAILED** " + ", ".join(f"`{n}`" for n in t["failing"])
    rows.append(f"| `cargo test -p {crate} --test {stem}` | {c} |")
    target_rows.append({"package": crate, "target": stem, **(t["counts"] or {"passed": None, "failed": None, "ignored": None}), "failing": t["failing"],
                        "early_returns": len(target_early.get((crate, stem), []))})
host_table = "\n".join(rows)

# 2. the attention oracle without and with the four withheld goldens
def attn(name: str):
    text = read(name)
    m = RES.findall(text)
    if len(m) != 1:
        sys.exit(f"{name}: {len(m)} `test result:` lines, expected 1")
    secs = re.search(r"finished in ([0-9.]+)s", text)
    return {"passed": int(m[0][1]), "failed": int(m[0][2]),
            "seconds": float(secs.group(1)) if secs else None,
            "failing": re.findall(r"^test (\S+) \.\.\. FAILED$", text, re.M),
            "ok_tests": re.findall(r"^test (\S+) \.\.\. ok$", text, re.M),
            "no_such_file_lines": len(re.findall(r"No such file or directory", text))}

attn_without = attn("attn-oracle-without-goldens.txt")
attn_with = attn("attn-oracle-with-goldens.txt")
attn_with["early_returns"] = [ln.partition(" ... ")[0] for ln in read("attn-oracle-with-goldens-notrun.txt").splitlines() if ln.strip()]
if not set(attn_with["early_returns"]) <= set(attn_with["ok_tests"]):
    sys.exit("attn-oracle-with-goldens-notrun.txt names a test that is not among the passes")
golden_bytes = [int(a) for a, b in (ln.split(None, 1) for ln in read("attn-oracle-goldens-bytes.txt").splitlines()) if not b.strip() == "total"]
if len(golden_bytes) != 4:
    sys.exit(f"attn-oracle-goldens-bytes.txt: {len(golden_bytes)} files, expected 4")

# 3. the flake: three loops, counted from their run lines (the summary line must agree)
def loop(name: str):
    runs = bad = 0
    failing = {}
    summary = None
    for ln in read(name + ".txt").splitlines():
        m = re.match(r"run (\d+) (ok|FAILED)\s*(.*)$", ln)
        if m:
            runs += 1
            if m.group(2) == "FAILED":
                bad += 1
                for n in filter(None, m.group(3).split(",")):
                    failing[n] = failing.get(n, 0) + 1
        elif ln.startswith("summary:"):
            summary = ln
    m = re.match(r"summary: (\d+) failures in (\d+) runs", summary or "")
    if not m or int(m.group(1)) != bad or int(m.group(2)) != runs:
        sys.exit(f"{name}.txt: the summary line disagrees with its run lines")
    return {"runs": runs, "failures": bad, "failing_tests": failing}

flake = {"cargo_loop": loop("flake-cargo-loop"), "binary_default": loop("flake-binary-default"), "binary_single_thread": loop("flake-binary-single-thread")}

# 4. the probe
PL = re.compile(r"PROBE plain reply\s+(\d+) ids: ok\s+(\d+)\s+503\s+(\d+)\s+other\s+(\d+)\s+\(of (\d+), (\d+) threads\)")
PR = re.compile(r"PROBE tool-call reply\s+(\d+) ids: ok\s+(\d+)\s+503\s+(\d+)\s+other\s+(\d+)\s+\(of (\d+), (\d+) threads\)")
PI = re.compile(r"PROBE tool-call reply: (\d+) token ids")
PP = re.compile(r"PROBE paced tool-call reply: ok\s+(\d+)\s+503\s+(\d+)\s+other\s+(\d+)\s+\(of (\d+), (\d+) threads, PROBE_SLEEP_US=(None|Some\(\"(\d+)\"\))\)")
lengths = read("probe-lengths.txt")
plain = [{"ids": int(m[0]), "ok": int(m[1]), "overloaded": int(m[2]), "other": int(m[3]), "requests": int(m[4]), "threads": int(m[5])} for m in PL.findall(lengths)]
real = [{"ids": int(m[0]), "ok": int(m[1]), "overloaded": int(m[2]), "other": int(m[3]), "requests": int(m[4]), "threads": int(m[5])} for m in PR.findall(lengths)]
ids = PI.findall(lengths)
if len(plain) < 5 or len(real) != 1 or len(ids) != 1 or int(ids[0]) != real[0]["ids"]:
    sys.exit("probe-lengths.txt: expected the plain rows, one tool-call row and one id count that agree")
paced = []
for m in PP.findall(read("probe-paced.txt")):
    paced.append({"pause_us": 0 if m[5] == "None" else int(m[6]), "ok": int(m[0]), "overloaded": int(m[1]), "other": int(m[2]), "requests": int(m[3]), "threads": int(m[4])})
if sorted(p["pause_us"] for p in paced) != [0, 200, 1000]:
    sys.exit("probe-paced.txt: expected runs with no pause, 200 us and 1000 us")
# the test helper's request carries max_tokens, which caps what a long scripted reply generates; probe-usage.txt is the server's own usage
UP = re.compile(r"PROBE usage ids\s+(\d+): status (\d+) completion_tokens (\d+) finish_reason \"(\w+)\"")
usage = [{"ids": int(m[0]), "status": int(m[1]), "completion_tokens": int(m[2]), "finish_reason": m[3]} for m in UP.findall(read("probe-usage.txt"))]
mt = re.search(r'"max_tokens":\s*(\d+)', read("probe-max-tokens.txt"))
if not mt or not usage or not any(u["ids"] > int(mt.group(1)) for u in usage):
    sys.exit("probe-usage.txt / probe-max-tokens.txt: expected the helper's max_tokens and at least one reply longer than it")
max_tokens = int(mt.group(1))
for u in usage:
    if u["status"] != 200 or u["completion_tokens"] != min(u["ids"], max_tokens):
        sys.exit(f"probe-usage.txt: a reply of {u['ids']} ids generated {u['completion_tokens']} tokens, expected {min(u['ids'], max_tokens)}")
probe_rows = sorted([{**p, "label": (f" (generates {max_tokens}: capped by max_tokens)" if p["ids"] > max_tokens else "")} for p in plain] + [{**real[0], "label": " (this test's own reply)"}], key=lambda r: r["ids"])
probe_table = "\n".join(["| scripted reply, token ids | requests | overflowed (HTTP 503) |", "|--:|--:|--:|"] + [
    f"| {r['ids']}{r['label']} | {r['requests']} | {r['overloaded']} |" for r in probe_rows])

# 5. identity of the run
pins = (here.parents[2] / "config" / "pins.sh").read_text()
run_sh = (here / "run.sh").read_text()
tool = read("toolchain.txt").splitlines()

# 4c and 5. the whole lib suites of the shared crates the document's touch list names, and which of the gb-model failures are the base's
base_sha = re.search(r"^BASE=([0-9a-f]{40})", run_sh, re.M).group(1)
shared_crates = re.search(r"^for c in ([a-z0-9 -]+); do$", run_sh, re.M).group(1).split()
CAUSES = (("No such file or directory", "a file that the public tree does not carry"), ("cudaErrorMemoryAllocation", "a CUDA allocation that a stub build refuses"))


def lib_suite(name: str) -> dict:
    t = read(name)
    c = counts(t)
    if c is None:
        sys.exit(f"{name}: no `test result` line")
    failing = [{"test": m.group(1), "cause": next((why for key, why in CAUSES if key in m.group(2)), "other")}
               for m in re.finditer(r"^---- (\S+) stdout ----\n(.*?)(?=^---- |^failures:|\Z)", t, re.M | re.S)]
    listed = re.findall(r"^    (\S+)$", t.rsplit("failures:", 1)[-1], re.M) if failing else []
    if sorted(f["test"] for f in failing) != sorted(listed) or len(failing) != c["failed"]:
        sys.exit(f"{name}: the failures section, its list and the failed count disagree")
    return {**c, "failing": sorted(failing, key=lambda f: f["test"])}


shared = {c: lib_suite(f"lib-{c}.txt") for c in shared_crates}
base_model = lib_suite("lib-gb-model-base.txt")

# 4c'. the lib passes that announced an early return (one test at a time, `test NAME ... not run: ...`), by the reason each gives
def early_returns(crate: str) -> list:
    rows = []
    for ln in read(f"lib-{crate}-notrun.txt").splitlines():
        name, sep, why = ln.partition(" ... ")
        if not (name and sep and why):
            sys.exit(f"lib-{crate}-notrun.txt: not a `NAME ... reason` line: {ln!r}")
        rows.append({"test": name, "why": why})
    return rows


def reason_class(why: str) -> str:
    if "has no CUDA kernels" in why:
        return "the build has no CUDA kernels"
    if "no CUDA device" in why or "no CUDA in this build" in why:
        return "no CUDA device"
    if any(k in why for k in ("is not on this machine", "not set", "unset")):
        return "an input the test needs is not there"
    return "another reason"


early = {c: early_returns(c) for c in shared_crates}
for c, rows in early.items():
    if len(rows) > shared[c]["passed"]:
        sys.exit(f"{c}: {len(rows)} announced early returns but only {shared[c]['passed']} passes")
early_classes = {c: {k: sum(reason_class(r["why"]) == k for r in rows) for k in sorted({reason_class(r["why"]) for r in rows})} for c, rows in early.items()}


# 4c', 1b. the tests whose output has a broader skip-like word but did not announce an early return (`otherhits` in run.sh): lines to read, kept in
# meta.json so that "the matcher missed none" can be checked against them; they never overlap the announced early returns
def other_hits(name: str, announced: set) -> list:
    rows = []
    for ln in read(name).splitlines():
        name_, sep, line = ln.partition(" ... ")
        if not (name_ and sep and line):
            sys.exit(f"{name}: not a `NAME ... line` line: {ln!r}")
        if name_ in announced:
            sys.exit(f"{name}: {name_} is both an announced early return and an other hit")
        rows.append({"test": name_, "line": line})
    return rows


other = {c: other_hits(f"lib-{c}-otherhits.txt", {r["test"] for r in early[c]}) for c in shared_crates}
target_other = {}
for ln in read("targets-otherhits.txt").splitlines():
    p = ln.split("\t", 2)
    if len(p) != 3 or " ... " not in p[2]:
        sys.exit(f"targets-otherhits.txt: bad line {ln!r}")
    name_, _, line_ = p[2].partition(" ... ")
    if name_ in {r["test"] for r in target_early.get((p[0], p[1]), [])}:
        sys.exit(f"targets-otherhits.txt: {p[0]}/{p[1]} {name_} is both an announced early return and an other hit")
    target_other.setdefault((p[0], p[1]), []).append({"test": name_, "line": line_})
GLM_CHUNK_TEST = "families::glm::alloc::tests::the_chunk_scratch_is_priced_by_name_and_a_window_sized_chunk_adds_nothing"
glm_chunk_test_early = any(r["test"] == GLM_CHUNK_TEST for r in early["gb-model"])
target_early_classes = {}
for rows_ in target_early.values():
    for r in rows_:
        target_early_classes[reason_class(r["why"])] = target_early_classes.get(reason_class(r["why"]), 0) + 1
n_target_passes = sum((targets[k]["counts"] or {}).get("passed", 0) for k in order)
n_target_early = sum(len(v) for v in target_early.values())
shared_table = "\n".join(
    ["| crate, lib tests (the whole suite) | passed | failed | ignored | of the passes, returned early |", "|---|--:|--:|--:|--:|"]
    + [f"| `{c}` | {s['passed']:,} | {s['failed']} | {s['ignored']} | {len(early[c])} |" for c, s in shared.items()]
    + [f"| `gb-model` on the base `{base_sha[:8]}` | {base_model['passed']:,} | {base_model['failed']} | {base_model['ignored']} | not counted |"])


# 4e, 5, 5b. GLM's chunk bounds on the base and at the series head (a probe that needs no kernels), every figure from its PROBE lines
def glm_probe(label: str) -> dict:
    t = read(f"glm-chunk-probe-{label}.txt")

    def one(pat: str):
        m = re.search(pat, t, re.M)
        if not m:
            sys.exit(f"glm-chunk-probe-{label}.txt: no line for {pat!r}")
        return m
    chunks = dict(re.findall(r"^PROBE scratch_items_chunked\(window 128, chunk (\d+)\): (.*)$", t, re.M))
    select = {f"{f}/{c}": int(v) for f, c, v in re.findall(r"^PROBE prefill_chunk_for_contract\((\d+), (P[12])\) = (\d+)$", t, re.M)}
    if sorted(chunks) != ["127", "128", "4096", "4097", "8192", "8193"] or len(select) != 5:
        sys.exit(f"glm-chunk-probe-{label}.txt: expected six chunk rows and five selection rows")
    return {
        "moe_prefill_max_rows": int(one(r"^PROBE moe_prefill::MAX_ROWS = (\d+)$").group(1)),
        "p2_max_prefill_chunk": int(one(r"^PROBE glm P2_MAX_PREFILL_CHUNK = (\d+), MAX_PREFILL_CHUNK = \d+$").group(1)),
        "max_prefill_chunk": int(one(r"^PROBE glm P2_MAX_PREFILL_CHUNK = \d+, MAX_PREFILL_CHUNK = (\d+)$").group(1)),
        "p2_equals_max_rows": one(r"^PROBE P2_MAX_PREFILL_CHUNK == moe_prefill::MAX_ROWS: (true|false)$").group(1) == "true",
        "scratch_items_chunked": chunks,
        "prefill_chunk_for_contract": select,
    }


glm_chunk = {"base": glm_probe("base"), "series": glm_probe("series")}

# 4d. the CPU models of the MoE plan: every test by name, and the two that pin the parallel plan to the legacy plan
plan_tests = {m.group(1): m.group(2) for m in re.finditer(r"^test (\S+) \.\.\. (\w+)$", read("test-moe_plan_parallel_cpu.txt"), re.M)}
plan_counts = counts(read("test-moe_plan_parallel_cpu.txt"))
LEGACY_TESTS = ["parallel_plan_is_bit_identical_to_legacy_on_dispersed_routes", "parallel_plan_is_bit_identical_to_legacy_on_hot_routes"]
if plan_counts is None or plan_counts["passed"] != len(plan_tests) or any(plan_tests.get(t) != "ok" for t in LEGACY_TESTS):
    sys.exit("test-moe_plan_parallel_cpu.txt: expected a result line that counts its test lines and the two legacy bit-identity tests, ok")

meta = {
    "name": "series-host-tests",
    "date": read("started-utc.txt").strip()[:10],
    "scope": "the test targets that the engine series adds, run on the host (no GPU, no pack, no node) at the series head, and what they showed; not an engine-pin record",
    "series": {
        "head": read("series-head.txt").strip(),
        "base": re.search(r"^BASE=([0-9a-f]{40})", run_sh, re.M).group(1),
        "dev_head_the_four_goldens_came_from": re.search(r"^REXL3_COMMIT=([0-9a-f]{40})", pins, re.M).group(1),
    },
    "host": {"rustc": tool[0], "cargo": tool[1], "os_arch": tool[2], "env": "REXL3_NO_CUDA=1, cargo test --locked"},
    "started_utc": read("started-utc.txt").strip(),
    "finished_utc": read("finished-utc.txt").strip(),
    "commands": ["sh run.sh SERIES_WORKTREE DEV_HEAD [BINARY_RUNS] [CARGO_RUNS]", "python3 derive_meta.py"],
    "targets": {"count": len(order), "failing_targets": [f"{c}/{s}" for c, s in order if targets[(c, s)]["failing"] or targets[(c, s)]["counts"] is None],
                "passes": n_target_passes, "early_returns": n_target_early, "early_return_classes": target_early_classes,
                "early_return_tests": {f"{c}/{s}": [r["test"] for r in v] for (c, s), v in sorted(target_early.items())},
                "other_hits": {f"{c}/{s}": v for (c, s), v in sorted(target_other.items())}, "rows": target_rows},
    "attn_oracle": {"without_goldens": attn_without, "with_goldens": attn_with, "golden_files": 4, "golden_bytes": sum(golden_bytes)},
    "flake": {"test": "inkling2_format::a_framed_tool_call_comes_back_as_a_tool_call", **flake},
    "probe": {"reply_ids_of_the_test": real[0]["ids"], "channel_capacity_messages": 64, "max_tokens": max_tokens, "usage": usage, "plain": plain, "tool_call": real[0], "paced": sorted(paced, key=lambda p: p["pause_us"])},
    "shared_lib": {
        "crates": {c: {k: s[k] for k in ("passed", "failed", "ignored")} for c, s in shared.items()},
        "gb_model_failing": shared["gb-model"]["failing"],
        "gb_model_on_the_base": {**{k: base_model[k] for k in ("passed", "failed", "ignored")}, "failing": base_model["failing"]},
        "failing_same_as_the_base": [f["test"] for f in shared["gb-model"]["failing"]] == [f["test"] for f in base_model["failing"]],
        "moe_plan_cpu": {**plan_counts, "tests": plan_tests, "legacy_identity_tests": LEGACY_TESTS},
        "early_returns": {"classes": early_classes, "glm_chunk_test_is_one": glm_chunk_test_early, "tests": {c: [r["test"] for r in rows] for c, rows in early.items()}, "other_hits": other},
        "glm_chunk_bounds": glm_chunk,
    },
}
(here / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
(here / "summary.md").write_text(
    "<!-- host-table:start -->\n" + host_table + "\n<!-- host-table:end -->\n\n<!-- probe-table:start -->\n" + probe_table + "\n<!-- probe-table:end -->\n\n"
    "<!-- shared-lib-table:start -->\n" + shared_table + "\n<!-- shared-lib-table:end -->\n")


def readme_guard() -> None:
    """README.md quotes census figures in prose. Each must equal the data it summarizes, so a figure that went stale (as `22` did when a matcher
    fault was fixed) stops the derivation instead of surviving in the text. A sentence that was reworded no longer matches: change the guard with it."""
    text = (here / "README.md").read_text(encoding="utf-8")
    graphs = ("gb-model", "inkling2_loop_graphs")
    want = [
        (r"(\d+) of its tests fail, and the same (\d+) fail on the base", (len(shared["gb-model"]["failing"]), len(base_model["failing"]))),
        (r"(\d+) of the `gb-model` passes and (\d+) of the `gb-cuda` passes announce an early return", (len(early["gb-model"]), len(early["gb-cuda"]))),
        (r"Inkling families' (\d+) `gb-model` lib passes", (counts(lib["gb-model --lib inkling2"])["passed"],)),
        (r"(\d+) of the (\d+) passes announce an early return \(item 10", (n_target_early, n_target_passes)),
        (r": (\d+) because there is no CUDA device, (\d+) because a rig", (target_early_classes.get("no CUDA device", 0), target_early_classes.get("an input the test needs is not there", 0))),
        (r"`inkling2_loop_graphs` for (\d+) of its (\d+)", (len(target_early[graphs]), targets[graphs]["counts"]["passed"])),
        (r"(\d+) `gb-model` tests are listed, no test of another suite and none of the targets", (len(other["gb-model"]),)),
    ]
    bad = []
    for pat, vals in want:
        m = re.search(pat, text)
        if not m:
            bad.append(f"README.md has no sentence matching {pat!r}: the text changed, change the guard with it")
        elif tuple(int(g.replace(",", "")) for g in m.groups()) != tuple(vals):
            bad.append(f"README.md says {tuple(m.groups())} for {pat!r}; the data says {tuple(vals)}")
    if any(v for c, v in other.items() if c != "gb-model") or target_other:
        bad.append("README.md item 8 says that only gb-model tests are listed as other hits; the data lists others")
    if bad:
        sys.exit("\n".join(bad))


readme_guard()
print(f"wrote meta.json and summary.md: {len(order)} targets, failing {meta['targets']['failing_targets']}, "
      f"flake default {flake['binary_default']['failures']}/{flake['binary_default']['runs']}, single {flake['binary_single_thread']['failures']}/{flake['binary_single_thread']['runs']}, "
      f"cargo {flake['cargo_loop']['failures']}/{flake['cargo_loop']['runs']}")
