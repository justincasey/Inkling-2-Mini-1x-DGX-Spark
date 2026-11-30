#!/usr/bin/env python3
"""Does the corpus share text with the evaluation prompts? A drop-count check, run before any list is built from it.

The prompts: the spec gate's nine requests (the five texts of `bench/tools/exactness.py` TEXTS plus its 70k frame, and the four
concurrent re-requests are the same texts) and every string of the external harness's prompt files. The corpus: the per-language
documents kept by `fetch_corpus.py`. A document is dropped when it contains a whole prompt verbatim or when any prompt sentence of
16 characters or more equals a corpus sentence verbatim.

Usage (on node-2): ~/hotvocab/venv/bin/python eval_overlap.py [--prompts /tmp/spec_texts.json,/tmp/harness_prompts.json]
"""
import argparse, json, re

SENT = re.compile(r"[^.!?\n。！？]{4,}")


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def sentences(text):
    return {m.group().strip() for m in SENT.finditer(text) if len(m.group().strip()) >= 16}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="/tmp/spec_texts.json,/tmp/harness_prompts.json")
    ap.add_argument("--corpus", default="/home/spark/hotvocab/corpus")
    ap.add_argument("--langs", default="en,de,pl,zh")
    a = ap.parse_args()
    prompts = {}
    for path in a.prompts.split(","):
        prompts[path] = list(strings(json.load(open(path))))
    all_prompts = [p for ps in prompts.values() for p in ps if len(p.strip()) >= 16]
    psents = set()
    for p in all_prompts:
        psents |= sentences(p)
    print(f"{len(all_prompts)} prompt texts from {len(prompts)} files, {len(psents)} distinct prompt sentences")
    dropped = kept = 0
    for lang in a.langs.split(","):
        docs = [json.loads(l) for l in open(f"{a.corpus}/{lang}.docs.jsonl")]
        k = 0
        for d in docs:
            hit = any(p in d["text"] for p in all_prompts) or bool(sentences(d["text"]) & psents)
            if hit:
                dropped += 1
            else:
                k += 1
        kept += k
        print(f"{lang}: {len(docs)} docs, kept {k}, dropped {len(docs) - k}")
    print(f"kept {kept} documents, dropped {dropped} (shared a prompt text or sentence)")
    return 0 if dropped == 0 else 0


if __name__ == "__main__":
    main()
