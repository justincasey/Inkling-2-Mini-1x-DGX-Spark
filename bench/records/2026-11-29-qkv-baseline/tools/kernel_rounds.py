#!/usr/bin/env python3
"""kernel_rounds.py REPORT.sqlite [--one-rows]: the per-kernel decode baseline of a `nsys export --type sqlite` of the server.

A decode step is one window graph launch on the engine thread (`cudaGraphLaunch`, the thread that issues most of them); the
proposal graph of the drafter is the other launch (131 nodes, span ~3 ms). A round is the interval between two window
launches. `--one-rows` keeps only the windows that ran one row (span < 21 ms: the rows ladder of docs/DECODE-SPEED.md puts 1
row at 19.1 ms and 2 rows at 22.5 ms), which is the step a serial round costs.

Prints, for the kept windows: the span of the window, the round period (window launch -> next window launch), the period of
serial rounds (next launch a window, no proposal between), and per kernel (short name and gridX) launches per window, the
median duration of a launch, the sum of a window's launches, and the achieved GB/s where a weight size is known
(kW_BYTES, constants below applied to `linear_kernel` grid 8 (wk, wv) and grid 3 (wr); the sizes are the record's of
docs/DECODE-SPEED.md: 1.77 MB and 0.66 MB a launch).
Kernel durations of PDL launches include their wait for the predecessor, so per-launch medians are comparable across engines
only when the launch order is the same.
"""
import argparse
import collections
import sqlite3
import statistics

KW_BYTES = {8: 1.77e6, 3: 0.66e6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--one-rows", action="store_true", help="keep only windows of one row (span < 21 ms)")
    ap.add_argument("--rows-max-us", type=float, default=21000.0, help="1-row windows are those with a span below this (us)")
    args = ap.parse_args()

    db = sqlite3.connect(args.db)
    s = dict(db.execute("select id, value from StringIds"))
    name = lambda i: s.get(i, "?")
    k = db.execute("select start, end, correlationId, shortName, gridX, gridY, gridZ from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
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
    windows = sorted(i for i, v in win.items() if len(v) > 200)
    kept = [i for i in windows if span[i] < args.rows_max_us] if args.one_rows else windows
    print("graph launches %d, windows %d, kept %d, kernels %d" % (len(gl), len(windows), len(kept), len(k)))
    if not kept:
        raise SystemExit("no window kept: lower --rows-max-us")
    print("window span us: median %.1f  min %.1f  max %.1f" % (statistics.median(span[i] for i in kept), min(span[i] for i in kept), max(span[i] for i in kept)))
    period = [(min(a[0] for a in win[j + 1]) - min(a[0] for a in win[j])) / 1e3 for j in kept if j + 1 in win]
    serial = [(min(a[0] for a in win[j + 1]) - min(a[0] for a in win[j])) / 1e3 for j in kept if j + 1 in win and len(win[j + 1]) > 200]
    for label, v in (("round period (window->next window)", period), ("serial round period (no proposal between)", serial)):
        if v:
            print("%s: n %d  median %.1f us" % (label, len(v), statistics.median(v)))
    agg = collections.defaultdict(list)
    for i in kept:
        for a in win[i]:
            agg[(name(a[3]), a[4])].append((a[1] - a[0]) / 1e3)
    print("%-26s %6s %7s %9s %12s %9s" % ("kernel", "grid", "perwin", "median_us", "sum_us/win", "GB/s"))
    total = 0.0
    for (n, g), d in sorted(agg.items(), key=lambda kv: -sum(kv[1])):
        total += sum(d)
        med = statistics.median(d)
        gbs = KW_BYTES[g] / med / 1e3 if n == "linear_kernel" and g in KW_BYTES else None
        print("%-26s %6d %7.1f %9.2f %12.1f %9s" % (n, g, len(d) / len(kept), med, sum(d) / len(kept), "" if gbs is None else "%.0f" % gbs))
    print("sum of all kernel us per window %.1f" % (total / len(kept)))


if __name__ == "__main__":
    main()
