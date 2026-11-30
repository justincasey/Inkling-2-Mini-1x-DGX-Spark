# cert-head: the certified greedy LM head is infeasible on this head (gate `cert-head`)

Engine `a2d915151b12cf2b820642f0950753ec86d1d2f9` (a LAB build of the pinned `59d08a9c`), node-1, GPU capped at 2,200 MHz, TP1, the pack
`vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw@44c78c9d`. Every number below is measured on this node with this pack; the raw run is
`raw/cert-head-measurement.txt` (600 rows of a real forward).

## Verdict

**No rigorous per-strip bound on this head can exclude a single strip: 0 of 1,571 strips, on all 600 rows measured.** The reason is
arithmetic and shows in the measurements: the pack's unembed columns each have unit norm (measured 1.0009-1.0026 over all 201,088 columns),
the head input row's norm is 52.7-206.7, so the Cauchy-Schwarz bound on any column is 53-207 while the best pre-softcap logit of the row is
11.3-63.2 — the bound exceeds the logit the screen must beat by **2.67x at its tightest, 4.82x median**. A screen with these numbers cannot
exclude anything, so its cost never matters. Shipped: nothing (the negative is the deliverable).

## The bound, and why it is rigorous

The head is `exl3_project` + the vocab tail: for the input row `x` (the final mix + norm, bf16 `[2304]`) and the EXL3 6-bit unembed
`W_q [2304, 201088]` with scales `suh [2304]`, `svh [201088]`, the kernel computes `y_c = svh[c] * (R (W_q (R (x * suh)))_c)` for a
128-column strip, `R` the orthonormal 128-point Hadamard (FWHT x 1/sqrt(128), applied on K and again on N — `gb_exl3::forward`'s own order).
`R` preserves the 2-norm, so Cauchy-Schwarz in the rotated space gives, exactly,

```text
|y_c| = |svh[c] * W_q[:, c] . R(x * suh)| <= ||svh[c] * W_q[:, c]||_2 * ||x * suh||_2 = ||w_c||_2 * ||x||_2
```

with `w_c` the effective column the kernel applies (rotations and scales folded in — `gb_exl3::decode_strip` returns it, and
`raw/cert-head-measurement.txt` line 2 *proves* it: the argmax column's dot with the dumped row is 25.823149 and the dumped logit is
20.899418 = `30 tanh(25.823149 / 30)` to every printed digit). The fp32 accumulation adds at most `k u / (1 - k u)` relative error
(`k = 2304`, `u = 2^-24`): 1.4e-4, taken as **`(1 + 2e-4)` on the bound** — the slack is three orders of magnitude smaller than the margins
measured below, so it changes nothing.

Softcap: the kernel stores `30 tanh(y / 30)`, so the bound must be compared with the pre-softcap logit `L* = 30 atanh(l*/30)` of the best
column examined so far (`l*` the stored value). A strip is skipped when `max_{c in strip} ||w_c|| * ||x|| * (1 + 2e-4) < L*`.

## Measured

`crates/model/tests/cert_head.rs` (lab test; `REXL3_INKLING2_LOOP_DIR` + `REXL3_CERT_HEAD_DUMP`):

1. **A real forward's rows.** `decode_step_timing` prefilled 600 real token ids at 3,800+ positions with `REXL3_INKLING2_LOOP_DUMP` on; the
   engine's own dump gives `h_final` (the unembed's input, `b.xq`, bf16 `[600, 2304]`) and `logits` (f32 `[600, 200058]`) — 624 MB, real
   weights, real activations, the same buffers the step reads.
2. **All 1,571 strip norms.** One `decode_strip` a strip over the pack's real trellis: **3,790 ms one-off** (the whole 201,088 x 2,304
   effective matrix), column norms per strip. Per-strip maximum column norm: **min 1.0009, median 1.0014, max 1.0026** — the pack normalises
   each unembed column, which is what decides this item.
3. **The exclusion test.** `||x||` per row: 52.7-206.7. `L*` (pre-softcap) per row: 11.30-63.17. Bound per strip:
   `1.0009..1.0026 x ||x|| x (1+2e-4)` = 53-207. **`bound / L*`: min 2.67, median 4.82, max 5.63 over the 600 rows -> 0 of 1,571 strips
   excludable on every row.**
4. **How loose the bound is, measured against the truth.** For 20 strips spread across the vocab, the true max `|logit|` of the strip against
   the same row: the bound is **5.97x to 18.34x** that value (strip 0: bound 112.159 vs true 18.803; strip 237: 112.176 vs 6.116). So even a
   *perfect* two-norm screen would have to be tightened by an order of magnitude before the comparison `bound < L*` could ever hold.
5. **A sketch cannot close the gap.** To exclude a strip the per-column bound must fall below `L* / ||x||`, i.e. below **0.055 to 1.20** where
   every column's norm is 1.0. A sketch that keeps the full norm but bounds the residual `delta_c` must then have `||delta_c|| < 0.055`, i.e.
   **retain 99.7 % of each column's energy** — the 6-bit weight itself. Reading ~100 % of the bytes to save ~0 % of them is not a screen.

## Why the floor argument does not rescue it

The exact read is at the bandwidth floor (347.5 MB in 1,483 us = 234 GB/s of a ~240 GB/s node ceiling, measured twice in this session), so
the only win is not reading it — and the bound cannot certify a skip. The one-off norm pass alone (3,790 ms) costs 2.5 full reads, so even a
useful screen would have to pay that back over a run.

## What was not done

The fallback item (more output blocks for `wk`/`wv` (`linear_kernel` 32 CTAs, 96 GB/s) and `wr` (18 CTAs, 57 GB/s), the MoE 64-column
precedent) was not started: this item's budget went to the head's measurement, and the fallback is an independent change with its own exactness
pass. Nothing in the serving path changed; the test is a lab instrument that skips without its two env vars, so `cargo test` is unchanged.

## State

Server not started for this item (all runs under `/tmp/rexl3-gpu.lock`); `./inkling2mini.sh status`: down, GPU idle at 2,190 MHz under the
unchanged 2,200 MHz cap; node 2 untouched; the engine worktree is clean on branch `glue-fusion` at `a2d91515`.

## Part 2: the sketch screen (the family Main asked to keep alive)

The first pass above falsifies the **norm** screen. The external construction is different: a *b*-bit approximation of each (unit-norm) column
with one scale a 128-column tile, plus the rigorous per-logit error bound `|err_c| <= ||w_c - w_hat_c||_2 * ||x||_2` (Cauchy-Schwarz on the
residual — the same identity as above, applied to `w - w_hat`), so a column is skipped when
`|s_hat_c| + ||delta_c|| * ||x|| * (1 + 2e-4) < L*`, where `s_hat_c` is the sketch's dot with the row. `cert_head_sketch_screen` measures it on
the same real dump (`raw/cert-head-sketch.txt`): 20 rows' exact pre-softcap logits, the first 8 of them through the sketch of all 201,088
columns at 4, 5 and 6 bits.

**The margin it must beat** (top-1 vs top-2, pre-softcap, 20 real rows): **min 0.126, median 1.384, max 3.600**. The argmax is usually
separated by about one logit unit, and once by an eighth of one — so a screen is only honest if it is tight to ~0.1.

**Survivors and bytes** (mean over the 8 sketched rows; "total" = the sketch's own bytes + the survivors' exact bytes, in units of the exact
6-bit head's 347.5 MB):

| sketch bits | columns that must still be read exactly | total read | verdict |
|---:|---:|---:|---|
| 4 | 99.73 % | 1.664x (578 MB) | worse than reading everything |
| 5 | 42.27 % | 1.256x (437 MB) | worse |
| 6 | 7.11 % | **1.071x** (372 MB) | the exclusion works, the sketch costs the whole head |

The curve is the answer: to get the survivors low enough to pay, the sketch has to be 6 bits — which *is* the exact read, so the screen pays a
7 % re-read for its trouble. The obvious tightening (a per-column scale instead of one a tile, or a residual-corrected sketch) shrinks the
residual norm by at most a factor of a few, while the survivor fraction at 5 bits (42 %) has to fall below ~33 % just to break even with the
sketch's own half-byte. **So the certified-head family is closed on this head, by the measured curve rather than by an argument**: the norm
screen excludes nothing, and every affordable sketch reads more than the 347.5 MB it means to avoid. Nothing was shipped; the fallback
(`wk`/`wv`/`wr` output blocks) remains untouched. Exactness note for the record: no screen can be allowed to exclude the true argmax — the
`assert_eq!(false_neg, 0)` in the test holds that on all 8 rows x 3 widths, and the near-tie rows (margins 0.126 and 0.354) are exactly the ones
that would have to be kept.
