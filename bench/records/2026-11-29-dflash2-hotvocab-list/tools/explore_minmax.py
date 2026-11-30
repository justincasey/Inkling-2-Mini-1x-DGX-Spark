#!/usr/bin/env python3
"""Explore: what per-language held-out coverage is reachable with <= 64 strip ranges at a column budget.

Selection uses the build halves only; held halves are read for the report. Max-min fairness across languages is found by
iterative reweighting (a language below the current minimum has its weight raised), which keeps the list language-neutral.
"""
import argparse, collections, json

LANGS = ["en", "de", "pl", "zh"]
STRIP = 128
HEAD = 201_088
VOCAB = 201_024
V = HEAD // STRIP
SPECIALS = (200_000, VOCAB)
RANGES = 64


def load(corpus, lang):
    return json.load(open(f"{corpus}/{lang}.build.ids.json")), json.load(open(f"{corpus}/{lang}.held.ids.json"))


def merge_runs(strips, sv, maxruns=RANGES):
    s = sorted(set(strips))
    runs = []
    for i in s:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    while len(runs) > maxruns:
        best = None
        for k in range(len(runs) - 1):
            a, b = runs[k][1] + 1, runs[k + 1][0]
            key = (b - a, sum(sv[j] for j in range(a, b)))
            if best is None or key < best[0]:
                best = (key, k)
        k = best[1]
        runs[k][1] = runs[k + 1][1]
        del runs[k + 1]
    return runs


def select(sv, budget, sp):
    """Top-k strips, merged to <=64 runs, with the largest k whose merged columns fit the budget."""
    order = sorted(range(V), key=lambda i: -sv[i])
    best = None
    for k in range(1, V + 1):
        runs = merge_runs(order[:k], sv)
        cols = sum((b - a + 1) * STRIP for a, b in runs)
        if cols > budget:
            break
        if all(not (a <= sp[0] and b >= sp[1]) for a, b in runs):
            best = runs
    return best if best is not None else runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/spark/hotvocab/corpus")
    ap.add_argument("--budgets", default="32768,65536,98304,131072")
    a = ap.parse_args()
    build, held = {}, {}
    for l in LANGS:
        build[l], held[l] = load(a.corpus, l)
    sp = (SPECIALS[0] // STRIP, (SPECIALS[1] + STRIP - 1) // STRIP - 1)
    for budget in [int(x) for x in a.budgets.split(",")]:
        wl = {l: 1.0 for l in LANGS}
        for it in range(12):
            sv = [0.0] * V
            for l in LANGS:
                w = collections.defaultdict(float)
                n = len(build[l])
                for t in build[l]:
                    w[t // STRIP] += 1.0 / n
                for i, x in w.items():
                    sv[i] += wl[l] * x
            for i in range(sp[0], sp[1] + 1):
                sv[i] = 0.0  # the specials are kept anyway
            runs = select(sv, budget, sp)
            st = set()
            for lo, hi in runs:
                st.update(range(lo, hi + 1))
            st.update(range(sp[0], sp[1] + 1))
            covs = {l: sum(1 for t in build[l] if t // STRIP in st) / len(build[l]) for l in LANGS}
            m = min(covs.values())
            wl = {l: wl[l] * (m / covs[l]) ** 0.5 for l in LANGS}
        hcov = {l: sum(1 for t in held[l] if t // STRIP in st) / len(held[l]) for l in LANGS}
        cols = sum((hi - lo + 1) * STRIP for lo, hi in runs) + (sp[1] - sp[0] + 1) * STRIP
        print(f"budget {budget}: {len(runs)+1} ranges, {cols} cols  build " + " ".join(f"{l} {covs[l]:.4f}" for l in LANGS)
              + "  held " + " ".join(f"{l} {hcov[l]:.4f}" for l in LANGS))


if __name__ == "__main__":
    main()
