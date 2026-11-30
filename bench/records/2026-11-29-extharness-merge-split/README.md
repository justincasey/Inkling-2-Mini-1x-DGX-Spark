# extharness-merge-split: the attention merge split — tried, measured, reverted (gate `extharness-merge-split`)

Engine `de8d023208900cf73e44372a85e45070e48fb6ec` (the change) on node-1; the tree returns to `9f4fcbea` by `86b04e9a` (the revert).
**Result: fail — the change is exact but does not move the step, so it is not a win and is reverted.**

## The change (exact)

`merge_kernel` (`csrc/inkling2_attn.cu`) folds, for one (row, query head), the chunk partials into the head's 128 outputs, one thread a
dimension. An element's fold depends on its own dimension's partials and on per-chunk coefficients alone, so block z was made to fold the
dimensions `[64z, 64z+64)`: `grid (rows, KV*GR, 2)`, the coefficients computed identically in both CTAs, 48 CTAs a launch instead of 24.
Exactness: `golden attn` (kernel hashes) 2 passed, `golden ops`/`moe`/`vision` passed, and `inkling2_loop_graphs` 9 passed
(`graph_replay_equals_eager`, every window-candidate equality). No bit moved.

## The measurement, and the diagnosis it corrects

| | before (`9f4fcbea`) | after (`de8d0232`) |
|---|---:|---:|
| `merge_kernel` grid | 1x24x1, 24 CTAs | 1x24x2, 48 CTAs |
| `merge_kernel` median | 28.54 us | 28.16 us |
| `attn_kernel` (sliding) median | 28.54 us | 28.16 us |
| step, 8 rows, 100 windows | 32,594 us (5 boots: 32,473-32,649) | **32,587 us** |
| step, 1 row, under nsys | 20,455-20,468 us | 20,378 us |

`raw/merge-after.txt`, `raw/attention-per-visit-before.txt`, `raw/step-after.txt`. The split moved the kernel by 0.38 us (1.3 %) and the step
not at all (inside the ±15 us repeatability).

**Why**: the two medians are *equal* — `merge_kernel` 28.16 and `attn_kernel` 28.16 — because a PDL launch's measured duration includes its
`griddepcontrol.wait` for the predecessor. The merge's 28.5 us was never its own work (its fold is a few hundred floats); it was the
attention in front of it. My earlier scoping ("24 CTAs, 1.3 an SM, latency-bound") was wrong on that point: **a CTA-count argument cannot be
made on a kernel whose duration is its predecessor's**. Doubling its CTAs cannot shorten a wait.

The same caution applies to the other members of the chain (`prologue_kernel` 2 CTAs, `bias_kernel` 16, `ring_write` 1): their medians must be
read as waits until a profile shows the kernel running *alone* (an eager window, or the `--cuda-graph-trace=node` timeline's start offsets).
The attention side's real serial cost is `attn_kernel`'s own work — sliding 24.17 us + global 10.26 us a visit = 34.4 us — with the 99 KiB a CTA
shared footprint (2 CTAs an SM) as its limiter, which is a kernel rewrite, not a launch-shape change.

## Distance

ALL stays at the baseline **70.89** (step 31.96 ms, 2.179 tok/step); nothing to re-run on the external harness because the tree is byte-identical
to it again. Reaching 76.8 still needs Δstep = 2.41 ms, and this item supplies none of it: the remaining candidates are item 2 (draft hot
vocabulary, ~2.3 ms at equal tokens/step per the scout's measurement — the only one of the list above the target), item 3 (draft GEMM tiles,
−0.36 ms) and item 4 (prompt copy, acceptance side).

## State

Worktree clean at `86b04e9a` (which restores `9f4fcbea`'s tree) on branch `glue-fusion`; node-1 runs the baseline engine again; server stopped; GPU
idle at 2,190 MHz under the unchanged cap; node 2 untouched.
