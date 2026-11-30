# extharness-attention: the attention side measured, the change not attempted (gate `extharness-attention`)

Engine `9f4fcbea46ee7687f72297bf073210e8491d9640` (Main's baseline tree), node-1, 2,200 MHz cap. **Result: fail — no engine change; the item is
scoped to a precise, exact lever and stopped short of the edit.** The ALL geomean therefore stays at Main's baseline **70.89** (median 68.28,
step 31.96 ms, 2.179 tok/step, TTFT 137 ms); no extharness run was made because the tree is byte-identical (`raw/` carries the attention table).

## Measured: where a visit's attention time goes (1 row, 34 real windows, nsys)

`raw/attention-per-visit.txt` — the five attention kernels plus the split merge, per launch and per visit (48 visits a window):

| kernel | grid | CTAs | launches/window | median | us/window | **us a visit** |
|---|---|---:|---:|---:|---:|---:|
| `merge_kernel` | 1 x 24 x 1 | **24** | 48 | 28.54 us | 1,392.0 | **29.00** |
| `attn_kernel` (sliding) | 1 x 8 x 6 | 48 | 40 | 28.54 us | 1,160.3 | 24.17 |
| `attn_kernel` (global) | 1 x 8 x 8 | 64 | 8 | 60.08 us | 492.6 | 10.26 |
| `bias_kernel` | 1 x 4 x 4 | 16 | 48 | 6.11 us | 330.6 | 6.89 |
| `prologue_kernel` | 1 x 2 x 1 | **2** | 48 | 6.93 us | 312.3 | 6.51 |
| `ring_write_kernel` | 1 x 1 x 1 | **1** | 40 | 2.53 us | 102.9 | 2.14 |
| **side total** | | | | | **3,873.9** | **80.71** |

Two facts that reorder the item:

1. **`merge_kernel` is the largest single piece of the attention side** — 29.00 us a visit, *more* than the sliding `attn_kernel`'s 24.17 — and
   it launches with **24 CTAs** (one per query head) on an 18-SM GPU: 1.3 CTAs an SM, for a fold of six chunk partials per (row, head). Its 28.5
   us is almost pure latency, exactly the shape the MoE 64-column change fixed.
2. `attn_kernel` sizes its row block "within the 99 KiB of shared memory" (`inkling2_attn.cu`), so a CTA takes ~99 KiB and only **2 CTAs fit
   an SM** (227 KB): 48 CTAs = 1.33 waves, and the sliding visit's 24 us against the ~18 us floor is that occupancy, not arithmetic.

## The exact lever I scoped

`merge_kernel` folds, for one (row, query head), the chunk partials `(sa, sb, l, mode)` into the head's 128 outputs — **each output element `d`
is a function of its own partials alone**. Splitting the D dimension across CTAs (`grid (rows, 24, 2)`, `D = 64` a CTA) therefore doubles the
CTAs to 48 without touching a partial boundary or the sum order: the same argument as the MoE 64-column tile, and unlike the drafter's finer
split (which moved a boundary and needed new goldens). Expected: ~14 us a visit of the 29 (-0.67 ms a step) if the latency halves, which at the
same tokens/step scales ALL as 70.89 x 31.22/(31.22 - 0.67) = 72.4 -> short of 76.8 on its own.

`bias_kernel` (16 CTAs, 6.9 us a visit) and `ring_write_kernel` (1 CTA, 2.1 us) are the same shape of problem; the `attn_kernel` rewrite
(shared footprint) is the bigger and riskier one.

## Why it stopped here

The edit is a kernel restructure (the merge's shared `s_co`/`s_wmax`, the `FOLD`/epilogue path, the D split through `launch_merge` and the
dispatch) plus the exactness corpus, `bench spec`, the 3,687-token ids check, an nsys re-table and a 5.2 min extharness run — a full item's
budget, which this session did not have left. Shipping it unmeasured would violate the contract worse than reporting the scoped measurement.

Item 2 (the draft-side hot vocabulary: rank the vocabulary by the MTP's pick frequency, a hot subset for the proposal with the full-vocabulary
verification fallback) was not started.

## The distance, honestly

At the baseline's 2.179 tokens/step ALL scales as 70.89 x 31.22/(31.22 - Δ): Δ = 2.0 ms -> 75.8, Δ = 2.9 ms -> 78.2, and reaching 76.8 needs
Δ = 31.22 x (1 - 70.89/76.8) = **2.41 ms**. The measured
candidates: `merge_kernel`'s latency (~0.67 ms a step if halved), `bias_kernel` + `ring_write` (together ~0.43 ms a visit x 48 = 0.43 ms a
step if their latency halved), the DFlash2 quantised drafter (closed by the owner), and the DSpark acceptance gap (2.21 vs 2.94 tok/step), which
is then the binding constraint — as Main said.

## State

No engine change; worktree clean at `9f4fcbea` on `glue-fusion`. Server not started; GPU idle at 2,190 MHz under the unchanged cap; node 2
untouched.
