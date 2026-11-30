# dflash2-propose-range: the proposal attributed — the head is material (gate `dflash2-propose-range`)

Engine `65e4e6b0` (the `dq8` line), node-2, 2,200 MHz cap, TP1, bootstrap profile. Instrument: the nsys timeline of the harness run
(`nsys -t cuda`, `dflash2_mini_acceptance`, the 4-bit draft, 153 proposals — `raw/propose-attribution.txt`).

**Answer to the blocking question: the head is material.** The draft's unembed is **1,502 us of the proposal, exactly one launch**
(`linear_kernel`, grid `(1571, 1)` = 201,088 columns / 128 a block; 154 such launches over 153 proposals), i.e. 34% of post-fix 4.43 ms
and the largest single item after the fp4 weights (~1.9-2.1 ms, 45%). The hot list is therefore worth its ~1.0-1.3 ms; the fp4
tensor-core shape is worth ~1 ms more and is the second lever.

## The attribution (no code change: the proposal is one contiguous burst of draft-only kernels)

A proposal's kernels are name-distinct from the target's, and the burst carries exactly one `(1571,1)` launch, which pins the pattern.
One burst of 17 proposals: 2,881 kernels, span **612.5 ms**, busy 604.9, gaps 7.6 — **35.9 ms a proposal** (the harness's own host
median was 34.5). Per proposal, launches x mean:

| item | launches | time | share |
|---|---:|---:|---:|
| `fp4_gemm_kernel` (the draft's 36 projections) | 46.7 | 33,500 us *(pre-fix; ~1.9-2.1 ms after)* | 45% |
| **`linear_kernel` grid (1571,1) — the draft head** | **1** | **1,502 us** | **34%** |
| `small_linear_k` (selector projection, gate/up/down of the block) | 11 | 173 us | 4% |
| `attn_split_kernel` + `attn_merge` + `attn_prep` + `ctx_kv` | 20 | 195 us | 4% |
| `f16_to_bf16_k` (the fp4 outputs back to bf16) | 46.6 | 56 us | 1% |
| `topk_stage1/2` + `walk_kernel` (the selector) | 3 | 84 us | 2% |
| `dynconv` + `rmsnorm` + `swiglu` + `copy_rows` + `embed` + `rot_in` + `plan` | 60 | 148 us | 3% |
| **gaps** (host launch overhead, ~170 launches a proposal) | | **448 us** | 6% |

## The hot list priced from the measured 1.50 ms (7.5 us a 1,000 columns)

| list | head read | saving | proposal (fp4 ~2.0 + rest 0.5 + gaps 0.3) |
|---:|---:|---:|---:|
| 201,088 (today) | 1.50 ms | — | 4.43 ms |
| 128K | 0.96 | −0.54 | 3.89 |
| 96K | 0.72 | −0.78 | 3.65 |
| 64K | 0.48 | −1.02 | 3.41 |
| 32K | 0.24 | −1.26 | 3.17 |

Round at depth 5 (window 31.6) 34.8-33.3 ms and depth 7 (38.5) 41.7-40.4 ms; the harness's depth-5 84.0 tok/s would become
86-88, and DSpark's 91.4 needs the deeper window to pay as well.

## What is not built here, and why

The list itself. It needs (a) a generic multilingual corpus — a few dozen sentences each of German, Polish, Chinese and English from
public text — tokenised by the **target's** tokenizer (the server's `/tokenize`), never the harness's nine prompts; (b)
`Draft::restrict_vocab(head, ranges)` (already on this proposal path through `SubHead`/`vocab_strips`/`remap_ids`) called from the
harness behind a list file; (c) held-out coverage per language and the out-of-list forced-rejection rate **before** any speed claim.
With the head measured at 1.50 ms the list is now the highest-value lever and the arithmetic above is its budget.

## State

No engine change in this item (the instrument is the existing profile plus the timeline); worktree `dq8` clean at `65e4e6b0`; no
server started; GPU idle under the 2,200 MHz cap; node 1 untouched.
