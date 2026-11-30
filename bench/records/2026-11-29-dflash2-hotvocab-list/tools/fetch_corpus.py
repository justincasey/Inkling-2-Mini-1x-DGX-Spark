#!/usr/bin/env python3
"""Fetch a per-language Wikipedia sample (>= 1M tokens a language) and split it by document into build/held halves.

Source: the HuggingFace datasets-server rows API on `wikimedia/wikipedia` (public, no auth), one config a language,
`20231101.<lang>`. Rows are whole articles, so the split is by document (not by sentence, which leaks vocabulary).
Tokenised by the pack's own `tokenizer.json` (the server loads the same file through the `tokenizers` crate).

Usage (on node-2):  ~/hotvocab/venv/bin/python fetch_corpus.py [--tokens 1150000] [--out ~/hotvocab/corpus]
Writes, per language: <lang>.docs.jsonl (id, title, split, n_tokens, text), <lang>.build.ids.json, <lang>.held.ids.json.
The request loop is resumable: re-running skips nothing, it starts from offset 0 again (rows are deterministic).
"""
import argparse, json, os, random, sys, time, urllib.parse, urllib.request
from tokenizers import Tokenizer

LANGS = ["en", "de", "pl", "zh"]
TOKENIZER = "/home/spark/models/Inkling-2-Mini-SAGE-REXL3-4.23bpw/tokenizer.json"
UA = "inkling2-hotvocab-corpus/1.0 (research; contact justin@example.invalid)"
API = "https://datasets-server.huggingface.co/rows"


def rows(lang: str, offset: int, length: int = 100, tries: int = 6):
    q = urllib.parse.urlencode(
        {"dataset": "wikimedia/wikipedia", "config": f"20231101.{lang}", "split": "train", "offset": offset, "length": length}
    )
    for k in range(tries):
        try:
            req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["rows"]
        except Exception as e:  # noqa: BLE001 - retry anything the server does once
            if k == tries - 1:
                raise
            wait = 2 ** k
            print(f"  {lang} offset {offset}: {e} (retry in {wait}s)", file=sys.stderr)
            time.sleep(wait)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2_400_000, help="stop a language at this many tokens (>= 1M + margin)")
    ap.add_argument("--out", default="/home/spark/hotvocab/corpus")
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = Tokenizer.from_file(TOKENIZER)
    tok.no_truncation()
    tok.no_padding()
    need = a.tokens
    for lang in LANGS:
        docs, total, offset = [], 0, 0
        while total < need:
            batch = rows(lang, offset)
            if not batch:
                print(f"{lang}: exhausted at offset {offset}", file=sys.stderr)
                break
            texts = [r["row"]["text"] for r in batch]
            encs = tok.encode_batch(texts)
            for r, e in zip(batch, encs):
                if len(e.ids) < 32:
                    continue  # stubs and redirects
                docs.append({"id": r["row"]["id"], "title": r["row"]["title"], "ids": e.ids, "text": r["row"]["text"]})
                total += len(e.ids)
            offset += len(batch)
            print(f"{lang} offset {offset}: {len(docs)} docs, {total} tokens")
            if offset > 40000:
                break
        # split by document, balanced on tokens: a deterministic shuffle, then each document to the lighter half
        random.Random(a.seed).shuffle(docs)
        build, held, nb, nh = [], [], 0, 0
        for d in docs:
            if nb <= nh:
                d["split"], build, nb = "build", build + d["ids"], nb + len(d["ids"])
            else:
                d["split"], held, nh = "held", held + d["ids"], nh + len(d["ids"])
        with open(f"{a.out}/{lang}.docs.jsonl", "w") as f:
            for d in docs:
                f.write(json.dumps({k: d[k] for k in ("id", "title", "split")} | {"n_tokens": len(d["ids"]), "text": d["text"]}) + "\n")
        json.dump(build, open(f"{a.out}/{lang}.build.ids.json", "w"))
        json.dump(held, open(f"{a.out}/{lang}.held.ids.json", "w"))
        print(f"{lang}: {len(docs)} docs, build {len(build)} tokens / held {len(held)} tokens, {len(set(build))} types in build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
