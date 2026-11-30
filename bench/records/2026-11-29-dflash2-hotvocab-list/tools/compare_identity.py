#!/usr/bin/env python3
"""Reply identity between two external-harness runs: per prompt, the generated text's sha256 must be equal.

Usage: compare_identity.py A.json B.json [--n 73]
Prints `identical K/N` and every differing key with its two hashes; exit 1 on any difference or a short set.
"""
import argparse, json, sys


def replies(path):
    """{key: (sha256, completion_tokens)} for every request of the run (external-harness-result/1 `requests`)."""
    d = json.load(open(path))
    out = {}
    for r in d["requests"]:
        key = r.get("key") or r.get("id") or f'{r.get("pos")}'
        out[key] = (r.get("sha256") or r.get("text_sha256"), r.get("completion_tokens"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n", type=int, default=73)
    a = ap.parse_args()
    ra, rb = replies(a.a), replies(a.b)
    keys = sorted(set(ra) & set(rb))
    diff = [k for k in keys if ra[k][0] != rb[k][0]]
    print(f"identical {len(keys) - len(diff)}/{len(keys)} (expected {a.n}); only in A {len(set(ra) - set(rb))}, only in B {len(set(rb) - set(ra))}")
    for k in diff:
        print(f"  DIFF {k}: {ra[k][0]} vs {rb[k][0]} ({ra[k][1]} vs {rb[k][1]} tokens)")
    ok = len(keys) == a.n and not diff and set(ra) == set(rb)
    print("IDENTICAL" if ok else "NOT IDENTICAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
