# dflash2-hotvocab: the coverage gate cannot be measured on this corpus, and the selection API is the blocker (gate `dflash2-hotvocab`)

Engine `65e4e6b0` (`dq8`), node-2, 2,200 MHz cap. **Result: fail — no list was wired and no speed claim is made.** The reason is
measured, not a judgement: a corpus of a few dozen sentences a language cannot size a 64K-entry list, and the head's selection API
accepts at most **4 contiguous ranges**, which is what forces any list to be coarse.

## 1. The corpus and the split (generic, held out — never the harness's prompts)

Public Wikipedia text, fetched at random per language, split in half by sentence: build on one half, measure on the other
(`raw/corpus.txt`, `tools/`). Tokenised by the **target's** own tokenizer through the server's `/tokenize`.

| language | build sentences | build tokens | held sentences | held tokens | distinct types (build) |
|---|---:|---:|---:|---:|---:|
| en | 18 | 522 | 19 | 522 | |
| de | 18 | 494 | 19 | 547 | **1,041 in total** |
| pl | 14 | 543 | 15 | 477 | |
| zh | 7 | 357 | 8 | 385 | |

2,300 build tokens and 1,931 held-out tokens, **1,041 distinct types** — against a 201,024-entry vocabulary. A unigram list built on
this corpus *saturates at 1,041 entries*: every size from 32K to 128K is the same list, and its out-of-list rate is **50-68% per
language** (`raw/coverage.txt`, the free-form rows) because the missing tokens are *unseen types*, not low-frequency ones. So the gate
you set ("if our 64K costs multilingual more than ~5 %") **cannot be evaluated here**: the measurement's own resolution at ~500 held-out
tokens a language is ±2 % near a 5 % threshold, and the corpus is three orders of magnitude short of what a vocabulary-coverage claim
needs.

## 2. What a real corpus would have to fight: the 4-range selection

Even with a proper corpus, the head's selection is the constraint. `Draft::restrict_vocab` goes through `vocab_strips`, which widens
every range outward to 128-column strips, merges them, and **requires at most 4 ranges and at least 64 strips**
(`draft.rs::vocab_strips`). A hot list of *individual* tokens is not expressible; the list must be ≤ 4 contiguous blocks. Built that way
from the same corpus, the best 4-block lists measure:

| list | held-out coverage en / de / pl / zh | build |
|---|---:|---:|
| 32K (4 x 8,192) | 0.718 / 0.667 / 0.593 / 0.865 | 0.791 / 0.638 / 0.589 / 0.885 |
| 64K (4 x 16,384) | 0.807 / 0.750 / 0.721 / 0.896 | 0.866 / 0.755 / 0.726 / 0.966 |
| 96K (4 x 24,576) | 0.900 / 0.863 / 0.809 / 0.836 | 0.944 / 0.828 / 0.827 / 0.880 |
| 128K (4 x 32,768) | 0.933 / 0.888 / 0.876 / 0.912 | 0.944 / 0.879 / 0.866 / 0.980 |

`raw/coverage.txt`, the ranges in `raw/ranges.txt`. At 64K the out-of-list rate is 10-28 % (worst Polish), at 128K 7-12 %: **even the
most generous 4-block list does not meet a 5 % line**, and this is a property of the 4-range cap, not of the list idea — the free-form
top-64K of a real corpus would cover the same text at ~97 % (the number the 64K claim rests on), and the strip-selection API cannot
express it.

## 3. What the next lane needs, in order

1. **A corpus that can carry the claim**: ≥ 10M tokens a language (a Wikipedia/CC-100 sample per language is enough), tokenised by the
   target's tokenizer, split build/held out by *document*.
2. **A selection path that takes a token list, not 4 ranges**: either relax `vocab_strips`' 4-range cap (the strip copy is
   `select_strips_timed` — more ranges means more head slices, which is exactly the 1.50 ms the list is meant to save, so the trade has
   to be measured) or a gather-based head path for the restricted case (the head's `[201088, 256]` read becomes a gathered `N x 256`).
3. Then the wiring (`Draft::restrict_vocab` is already on the DFlash2 proposal path through `SubHead`/`remap_ids`), and only then the
   acceptance and the proposal time: the priced expectation from the attribution (`raw/../2026-11-29-dflash2-propose-range`) is
   proposal 3.41 ms at 64K and a harness depth-5 round of ~34-35 ms, ~86-88 tok/s.

## 4. What is unchanged

No engine code changed in this item; the fp4 kernel and the wiring line are as the last record left them (isolated 4-bit cosine
0.992964, harness acceptance 0.7096, proposal 4,442 us). Replies untouched; the gates are the usual ones and none was re-run here
because nothing on the reply path or in the serving path changed.

## State

Server used only for `/tokenize` and stopped (`stop: SIGTERM`, `gpu: nothing of ours`); GPU idle under the unchanged 2,200 MHz cap;
`dq8` clean at `65e4e6b0`; node 1 untouched. The corpus, its token ids and the four range files are on node-2 at `~/hotvocab/`.
