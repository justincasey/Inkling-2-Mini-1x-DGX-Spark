# prefill-moe-blocks: four structural changes to the Mini's MoE prefill GEMMs, all measured slower (gate `prefill-moe-blocks`)

Engine `59d08a9c` (the pin) plus the uncommitted lab edits named below, node-2, GPU SM clock capped at 2,200 MHz (`raw/cap-proof.txt`),
TP1, bootstrap profile, shipping defaults `SPEC=dspark PREFIX_CACHE=on VISION=on`, greedy, `DROP_CACHES_EVERY_S=0`. The screen is the
engine test `inkling2_loop_prefill_perf::prefill_curve`: 32,768 tokens of the pack's own prose ids, chunk 4,096, one cold pass, the
per-chunk times and the last row's `PF_DIGEST`. Raw under `raw/`; `tools/screen.sh` is the run, `tools/prof_pf.py` the stage table.

**Result: fail — no variant beat the shipped blocks, so nothing was committed and the engine is the pin.**

## Where the time is (`nsys -t cuda`, one chunk, `raw/stage-table-depths-0-32k.txt`)

| Stage (ms a 4,096-row chunk) | depth 0 | depth 32K |
|---|---:|---:|
| MoE gate/up GEMM (378 launches) | 394.8 | 392.4 |
| MoE down GEMM (378) | 186.4 | 181.7 |
| dense EXL3 GEMM (288) | 205.8 | 204.7 |
| loop controllers, pair + blend (192) | 118.5 | 117.7 |
| MoE `rot_in` (126) | 107.7 | 106.1 |
| bf16 linears (400) | 93.0 | 94.6 |
| attention core, local (40) | 89.1 | 98.7 |
| MoE combine (48) | 74.3 | 74.2 |
| AttnRes mix (120) | 64.0 | 64.1 |
| attention bias tables (48) | 53.5 | 53.4 |
| dense rotation (172) | 40.8 | 40.6 |
| attention prologue (48) | 34.5 | 33.6 |
| attention core, global (8) | 31.3 | 359.5 |
| short conv (96) | 26.4 | 26.5 |
| **span of the chunk** | **1,536.9** | **1,872.1** |

The two routed-experts GEMMs are 581 ms of the 1,537 ms depth-0 chunk (37.8%) at 42% (gate/up) and 43% (down) of the 91.9 TFLOP/s fp16
peak. Every change below keeps the decode path's arithmetic bit for bit — the same k tiles in the same chains, the warps' sums added in
warp order and the splits in split order — and every one of them was **byte-exact before it was timed**: the digest is the shipped kernel's
in all five.

## The variants (32K screen, tok/s; the shipped blocks of the same binary in the same session)

| # | Change | 32K tok/s | against | digest |
|---|---|---:|---:|---|
| 0 | the shipped 2-tile blocks (`raw/variants/shipped.txt`) | 2,413.7 | — | equal |
| 0b | the same, a second run (`raw/variants/shipped-2.txt`) | 2,403.7 | — | equal |
| 1 | warp owns 32 columns and the whole K, the 12 chains in order in registers, no reduction through shared memory (`raw/variants/ownk-wholok.txt`) | 2,234.6 | **-7.4%** | equal |
| 2 | weight tiles staged in shared memory by `cp.async` (4 stages, 4-byte copies, per-warp ring) instead of the register ring (`raw/variants/cpasync4.txt`) | 2,117.9 | **-12.3%** | equal |
| 3 | a tile's 16 rows reduced in one pass through shared memory (`red` doubled; half the barriers) (`raw/variants/red16.txt`) | 2,105.6 | **-12.8%** | equal |
| 4 | the A fragments one step ahead in the 5-bit class too (`kAp` gives 0 there) (`raw/variants/ap1.txt`) | 2,400.4 | -0.55% | equal |

Measurements 1-3 are one cold pass each and 4 is the fifth run of an interleaved series (2,402.8 / 2,398.6 / 2,398.9 against
2,407.1 / 2,414.7 / 2,407.4 = -0.34% of the median); the shipped spread of two arbitrary runs is 0.4%, so only 1-3 are outside the noise.
A fifth direction, the column sweep halved (H = 4: a warp's 2 column tiles a sweep) and quartered (H = 8), was measured at 2,207.0 and
1,837.5 tok/s and rejected; its output was not saved.

## Why each one loses

* **1, the register reduction.** 32 columns a warp means four `mma` per k step against sixteen: the m16n8k16 chains of one warp no longer
  cover each other's latency, and the block's 8 warps cannot cover it either. It removes 32 barrier pairs an item (up to 16, the doc's
  "no warp reduction" experiment in `2026-11-23-prefill-baseline` was worth 1.2 ms of a 16.5 ms layer) and pays 4x the latency for it.
* **2, `cp.async`.** The weight tiles are four 128-byte reads a warp a k step; the register ring already issues them one step ahead. The
  ring is private per lane and free; the shared-memory stage adds a `lds` per word, a `cp.async.wait_group` and a `__syncwarp` a step, and
  four-byte `cp.async` copies (16-byte ones need an alignment the trellis does not promise). The dense pipe's win
  (`docs/PREFILL-SPEED.md`) was on A fragments shared by the whole block, not on a warp's own weights.
* **3, the one-pass reduction.** The reduction buffer goes from 8 to 16 rows a warp, which takes the block's shared memory from 49,152 to
  65,536 B: the second block an SM no longer fits, and the halved barrier count is worth far less than the halved warp count.
* **4, the 5-bit A prefetch.** Neutral to slightly negative: the 5-bit class already reads its weights one step ahead and its accumulators
  are at the 128-register line, so the extra eight registers cost what the prefetch gains.

## What this says about the ceiling

The MoE GEMM has to keep the decode plan's chains, and the shipped blocks already run the loop at 60% of the tensor floor
(`2026-11-23-prefill-moe-pipe-bounds`: the loop 9.2 ms of a 15.4 ms layer against 5.5 ms of floor, its compute path alone 7.0 ms). Both
cheap ways to hide the remaining memory path — a deeper register prefetch (the doc's PD = 2, tried there) and an asynchronous stage
(here) — cost more than they hide, and the register-free structure costs the instruction-level parallelism the mma need. The GEMM family's
share of a chunk (581 ms) is therefore not where a byte-exact 32K > 3,000 tok/s (414 ms a chunk) can come from on this engine: see
`docs/PREFILL-SPEED.md` "What the arithmetic says is left" for the floor arithmetic, and `2026-11-29-prefill-chunk` for the one change of
this lane that did move the 32K number (+1.7%, the chunk halving the fixed weight cost a chunk).
