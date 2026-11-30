#!/usr/bin/env python3
"""Per-position draft acceptance from two /metrics dumps (before and after a run): accepted / verified a position.

Usage: position_acceptance.py before.txt after.txt
Prints `position  accepted  verified  acceptance`, the same for mode="greedy" only, and p1 as `P1 <x>`.
"""
import re, sys

LINE = re.compile(r'^rexl3_spec_position_(accepted|verified|offered|reached)_total\{(.*?)\} ([0-9.e+]+)$')


def load(path):
    out = {}
    for line in open(path):
        m = LINE.match(line.strip())
        if not m:
            continue
        kind, labels, v = m.groups()
        lab = dict(p.split('="', 1) for p in labels.split(",") if '="' in p)
        lab = {k: v.rstrip('"') for k, v in lab.items()}
        out[(kind, lab.get("mode", ""), lab.get("position", ""))] = out.get((kind, lab.get("mode", ""), lab.get("position", "")), 0.0) + float(v)
    return out


def diff(b, a):
    return {k: a.get(k, 0.0) - b.get(k, 0.0) for k in set(a) | set(b)}


def main() -> int:
    d = diff(load(sys.argv[1]), load(sys.argv[2]))
    for mode in ("greedy", "sampled", ""):
        rows = sorted({int(p) for (k, m, p) in d if k == "accepted" and m == mode and p.isdigit()})
        if not rows:
            continue
        print(f"mode={mode or 'all'}")
        for p in rows:
            acc = d.get(("accepted", mode, str(p)), 0.0)
            ver = d.get(("verified", mode, str(p)), 0.0)
            if ver:
                print(f"  p{p} accepted {acc:.0f} verified {ver:.0f} acceptance {acc / ver:.4f}")
        p1v = d.get(("verified", mode, "1"), 0.0)
        if p1v:
            print(f"  P1 {d.get(('accepted', mode, '1'), 0.0) / p1v:.4f} over {p1v:.0f} verifies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
