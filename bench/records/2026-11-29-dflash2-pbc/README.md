# dflash2-pbc: the quantised draft — wired, measured, garbage (gate `dflash2-pbc`)

Engine `90b89271`, node-1, 2,200 MHz cap. Same 16 prompts and method as `2026-11-29-dflash2-pa`. **Result: fail.** The 8-bit and
4-bit drafts load and run, and their proposals are worthless: **acceptance 0 at every position of 5,008 blocks** for both. So their
timings (4,289 us and 7,358 us a proposal) are not usable numbers and the bf16 draft stays the only one that works.

## What was measured

| quant | proposal us (median of 5,008) | position-1 acceptance | 8-row window |
|---|---:|---:|---:|
| bf16 (as stored) | 5,958 | 0.679 | 38.65 ms |
| E4M3 + E8M0 per 32x32 tile | 4,289 | **0.000** | 38.04 ms |
| E2M1 + E8M0 per row x 32 | 7,358 | **0.000** | 38.27 ms |

Zero acceptance at position 1 in 1,252 blocks of every category is not a degraded draft, it is a broken one (a draft that proposes
at chance still lands ~0.2 of position 1 in the top-16). The 8-bit path is also not where the bytes say it should be (392 MB of
weights should be ~1.7 ms; the measured proposal is 4.3 ms), which points at the same defect.

## What is implemented

`Draft::load_geom_quant` packs every projection at load through the trunk's own block-scaled kernels —
`fp8_linear::pack_bf16` + `Fp8Weights` (E4M3, E8M0 per 32x32 tile) and `fp4_linear::pack_f32` + `Mxfp4Weights` (E2M1, E8M0 per
row and 32 inputs) — and converts their fp16 output into the pipeline's bf16 with a new elementwise kernel (`gb_f16_to_bf16`,
`csrc/draft_quant.cu`). The context absorb projects in 128-row chunks (the fp4 kernel's bound).

## What is not yet known, and the instrument built for it

The isolated check `draft_quantised_linear_matches_bf16` (in `crates/model/tests/inkling2_loop_dflash2.rs`) runs one projection both
ways on the same weights and inputs and prints the cosine: it was written and built but the GPU lock was held by the 4-bit run when
the item's budget ran out, so it has **not been run**. It answers "is the block-scaled kernel or my wiring wrong" in one call. The
plumbing to suspect first: the fp8 kernel is only called today by the DeepSeek trunk (whose weights arrive as fp8 with their own
scales from the pack, not from `pack_bf16` at load), so the pack-then-run combination on a draft weight is exercised here for the
first time.

## State

Server never started; GPU idle under the unchanged cap; node 2 untouched; engine clean at `90b89271`.
