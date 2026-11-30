#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""moe_table.py REPORT.sqlite [--rows-max-us N]: the MoE GEMV of a decode window, split by the kernel's own template arguments.

`nsys export --type sqlite` of a profile of the engine's replay harness (`decode_step_timing`, every window the same row count), then one line
per (demangled kernel name, grid) with the launches a window, the median duration, the summed duration and the bytes the launch's WORK reads
and the GB/s that implies.

The window is a `cudaGraphLaunch` on the engine thread, as in the 2026-11-29 baseline record's `kernel_rounds.py`; this script differs in
keeping `demangledName` (the template arguments: `moe_gemv_kernel<K2, CB, WK>` — K2 is twice the weight's bits) and the whole grid, and in
deriving the MoE GEMV's bytes: one 128-column block of one expert reads (K / SK) x 128 weights of `K2 / 2` bits, and a launch of one band does
that for every distinct expert the band's routing produced (`--experts N` from the caller: gridZ is the plan's upper bound `min(P, band size)`,
not the count).

  python3 moe_table.py /tmp/moe-r1.sqlite --experts 7,1      # gate/up and down: 4-bit band 7 experts, 5-bit band 1 (the prompt's route)
"""

from __future__ import annotations

import argparse
import collections
import re
import sqlite3
import statistics

SHAPES = {  # the Inkling 2 Mini's routed experts: (K, N) per projection
    "gateup": (2304, 1152),
    "down": (1152, 2304),
}
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--experts", default="", help="experts in the 4-bit band and in the 5-bit band (comma separated; default: bytes only)")
    ap.add_argument("--rows-max-us", type=float, default=0.0, help="keep only windows with a span below this (0: every window)")
    return ap.parse_args()


def main():
    args = parse_args()
    experts = {}
    if args.experts:
        for bits, n in zip((4, 5), (int(x) for x in args.experts.split(","))):
            experts[bits] = n
    db = sqlite3.connect(args.db)
    s = dict(db.execute("select id, value from StringIds"))
    name = lambda i: s.get(i, "?")
    k = db.execute(
        "select start, end, correlationId, shortName, demangledName, gridX, gridY, gridZ from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    rt = db.execute("select start, end, correlationId, nameId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
    gl = [r for r in rt if name(r[3]).startswith("cudaGraphLaunch")]
    tid = collections.Counter(r[4] for r in gl).most_common(1)[0][0]
    gl = sorted((r for r in gl if r[4] == tid), key=lambda r: r[0])
    corr = {r[2]: i for i, r in enumerate(gl)}
    win = collections.defaultdict(list)
    for a in k:
        if a[2] in corr:
            win[corr[a[2]]].append(a)
    span = {i: (max(a[1] for a in v) - min(a[0] for a in v)) / 1e3 for i, v in win.items()}
    kept = sorted(i for i, v in win.items() if len(v) > 200 and (args.rows_max_us <= 0 or span[i] < args.rows_max_us))
    print("graph launches %d, windows %d, kept %d, kernels %d" % (len(gl), len(win), len(kept), len(k)))
    if not kept:
        raise SystemExit("no window kept")
    print("window span us: median %.1f  min %.1f  max %.1f" % (statistics.median(span[i] for i in kept), min(span[i] for i in kept),
                                                               max(span[i] for i in kept)))
    agg = collections.defaultdict(list)
    for i in kept:
        for a in win[i]:
            agg[(name(a[4]), a[5], a[6], a[7])].append((a[1] - a[0]) / 1e3)
    print("%-64s %14s %7s %9s %12s %10s %10s" % ("kernel (template args)", "grid", "perwin", "median_us", "sum_us/win", "MB/launch", "GB/s"))
    total = 0.0
    for (n, gx, gy, gz), d in sorted(agg.items(), key=lambda kv: -sum(kv[1])):
        total += sum(d)
        med = statistics.median(d)
        mb = gbs = None
        m = re.search(r"moe_gemv_kernel<\(int\)(\d+), \(int\)(\d+), \(int\)(\d+)>", n)
        if m:
            k2, _cb, wk = int(m.group(1)), int(m.group(2)), int(m.group(3))
            sk = gy // (2 if gx == 9 else 1)          # the plan: grid y = mats * SK, mats 2 for gate/up, 1 for down
            k_ = SHAPES["gateup" if gx == 9 else "down"][0]
            per_expert = (k_ / sk) * 128 * (k2 / 2) / 8
            count = experts.get(k2 // 2, 1)
            mb = gx * gy * per_expert * count / 1e6
            gbs = mb * 1e3 / med
        print("%-64s %14s %7.1f %9.2f %12.1f %10s %10s" % (n[:64], "%dx%dx%s" % (gx, gy, gz), len(d) / len(kept), med, sum(d) / len(kept),
                                                          "" if mb is None else "%.3f" % mb, "" if gbs is None else "%.0f" % gbs))
    print("sum of all kernel us per window %.1f" % (total / len(kept)))


if __name__ == "__main__":
    main()
