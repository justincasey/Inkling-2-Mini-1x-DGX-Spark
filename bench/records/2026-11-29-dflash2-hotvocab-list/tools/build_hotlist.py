#!/usr/bin/env python3
"""Rank a hot vocabulary from the build halves and size it at 32K/64K/96K/128K columns of 128-column strips.

The unit of a list is one 128-column strip — `Draft::restrict_vocab` widens every range outward to strips, so a list is exactly a
set of strips, and its device cost is the columns kept (7.5 us per 1,000 measured on the full head). Two numbers therefore have to
be chosen together: how many columns to keep, and the cap `vocab_strips` needs (the maximal contiguous runs of the kept strips are
the ranges). Selection uses the build halves only; held halves are read for the report.

Weight: the mean over languages of each strip's share of that language's build tokens, with max-min reweighting so the list does not
favour the language whose text is easiest to cover (12 rounds of raising a laggard's weight by (min/cov)^0.5). The special-token
strip at the top of the vocabulary is always kept (no text corpus contains those ids).

Usage (on node-2): ~/hotvocab/venv/bin/python build_hotlist.py [--corpus ~/hotvocab/corpus] [--out ~/hotvocab]
"""
import argparse, collections, json, sys

LANGS = ["en", "de", "pl", "zh"]
STRIP = 128
HEAD = 201_088          # the lm_head's columns for this pack (201,024 vocab + padding)
VOCAB = 201_024         # cfg.text_config.vocab_size
V = HEAD // STRIP       # 1,571 strips
SPECIALS = (200_000, VOCAB)
SP = (SPECIALS[0] // STRIP, (SPECIALS[1] + STRIP - 1) // STRIP - 1)   # strips 1562..1570


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/spark/hotvocab/corpus")
    ap.add_argument("--out", default="/home/spark/hotvocab")
    ap.add_argument("--sizes", default="32768,65536,98304,131072")
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]
    build = {l: json.load(open(f"{a.corpus}/{l}.build.ids.json")) for l in LANGS}
    held = {l: json.load(open(f"{a.corpus}/{l}.held.ids.json")) for l in LANGS}
    sp_strips = set(range(SP[0], SP[1] + 1))

    def strip_weights(lang):
        w = collections.defaultdict(float)
        n = len(build[lang])
        for t in build[lang]:
            if t < VOCAB:
                w[t // STRIP] += 1.0 / n
        return w

    sw = {l: strip_weights(l) for l in LANGS}

    def coverage(strips, ids):
        return sum(1 for t in ids if t // STRIP in strips) / len(ids)

    def select(budget):
        """The max-min strip set within `budget` columns: iterative reweighting over the languages, top strips by weight."""
        wl = {l: 1.0 for l in LANGS}
        for _ in range(12):
            sv = [0.0] * V
            for l in LANGS:
                for i, x in sw[l].items():
                    sv[i] += wl[l] * x
            for i in sp_strips:
                sv[i] = 0.0
            keep = (budget - len(sp_strips) * STRIP) // STRIP
            top = set(sorted(range(V), key=lambda i: -sv[i])[:keep]) | sp_strips
            cov = {l: coverage(top, build[l]) for l in LANGS}
            m = min(cov.values())
            wl = {l: wl[l] * (m / cov[l]) ** 0.5 for l in LANGS}
        return top, cov

    def runs_of(strips):
        s = sorted(strips)
        runs = []
        for i in s:
            if runs and i == runs[-1][1] + 1:
                runs[-1][1] = i
            else:
                runs.append([i, i])
        return runs

    rows = []
    print("size    cols   ranges  held en/de/pl/zh                  out-of-list en/de/pl/zh        build en/de/pl/zh")
    for size in sizes:
        top, cov = select(size)
        held_cov = {l: coverage(top, held[l]) for l in LANGS}
        build_cov = {l: coverage(top, build[l]) for l in LANGS}
        runs = runs_of(top)
        ranges = [(lo * STRIP, min((hi + 1) * STRIP, HEAD)) for lo, hi in runs]
        cols = sum(hi - lo for lo, hi in ranges)
        rows.append({"size": size, "cols": cols, "n_ranges": len(ranges), "ranges": ranges,
                     "held_cov": held_cov, "build_cov": build_cov})
        print(f"{size//1024:4d}K {cols:6d} {len(ranges):7d}  " + " ".join(f"{held_cov[l]:.4f}" for l in LANGS)
              + "  " + " ".join(f"{1-held_cov[l]:.4f}" for l in LANGS) + "  " + " ".join(f"{build_cov[l]:.4f}" for l in LANGS))
        with open(f"{a.out}/ranges-{size//1024}k.txt", "w") as f:
            for lo, hi in ranges:
                f.write(f"{lo} {hi}\n")
    json.dump(rows, open(f"{a.out}/coverage.json", "w"), indent=1, default=str)

    rank = collections.defaultdict(float)
    for l in LANGS:
        n = len(build[l])
        for t in build[l]:
            rank[t] += 1.0 / n
    order = [t for t, _ in sorted(rank.items(), key=lambda x: -x[1])]
    print("\nfree-form top-N types (no strip alignment: the ceiling a range list is held to):")
    for size in sizes:
        sel = set(order[:size]) | set(range(SPECIALS[0], VOCAB))
        print(f"{size//1024:4d}K " + " ".join(f"{l} {sum(1 for t in held[l] if t in sel)/len(held[l]):.4f}" for l in LANGS))
    print(f"\nwrote {a.out}/ranges-{{32,64,96,128}}k.txt and coverage.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
