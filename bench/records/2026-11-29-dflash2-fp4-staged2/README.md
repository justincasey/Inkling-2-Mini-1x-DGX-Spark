# dflash2-fp4-staged2: the staged m16n8k16 kernel is built and correct; the in-situ weight read is 1.97 ms, not the 1.2 the budget needed (gate `dflash2-fp4-staged2`)

Engine `d30e6cc2` (`dq8`, one commit on `65e4e6b0`), node-2, 2,200 MHz cap, `DROP_CACHES_EVERY_S=0`. Raw outputs under `raw/`, the
instruments and the kernel snapshot under `tools/`.

**Result: partial — the kernel the handover asked for exists, is correct and is 1.85x the scalar kernel isolated (229.4 against 123.7
GB/s, the >= 200 gate holds), but with the weights cold — the regime a proposal actually pays, 208 MB read once — it reads at 120.3
GB/s and the draft's weights cost 1.97 ms, not the 0.9-1.1 ms budget. The scalar kernel is 2.10 ms in the same measurement, so the
arm is +6 % on this piece and the 8-bit proposal moves 4.35 -> ~4.22 ms, not to 3.1.** The rest of the record is the measurement that
says why, and it is not the arithmetic: the same strided read with no compute between visits reaches 288 GB/s at the kernel's own
parallelism.

## 1. What was built

`crates/cuda/csrc/fp4_linear.cu`, `fp4_gemm_mma_kernel`, selected in `gb_fp4_linear` for the decode shape when `x` is bf16 and the
shape is a whole number of 128-k / 32-column blocks (the scalar `fp4_gemm_sk_kernel` stays the fallback):

* a warp owns an n8 output tile; a block of **four** warps shares one staged x tile (32 columns);
* **x**: 16 B a thread into shared as the 16-row A tile (rows >= m zero, rows 8..15 zeroed once — the m16 half-waste is real), read
  back with `ldmatrix.x4`, so a lane holds `A[r][2j, 2j+1]`, `A[r+8][same]`, `A[r][2j+8, 2j+9]`, `A[r+8][same]` at `r = l/4`,
  `j = l%4`;
* **B**: the four lanes of a weight row load 16 B of nibbles each (32 k), decode through the 256-entry **packed-bf16** table times the
  block's E8M0 scale in **one `mul.rn.bf16x2` an entry** (exact: an E2M1 value times a power of two is a bf16, so the multiply cannot
  round), write the n8 x k16 tile layout, and `ldmatrix.x2` reads it back: `B[n = l/4][2j, 2j+1]` and the +8 k pair;
* one `__syncthreads` a K-block of 128 k (double buffered), three K-blocks of weights prefetched in registers **with the block's scale
  byte** (the scale read is a dependent global load otherwise and cost 2.2x on its own);
* the store uses **the C columns** (`2*(l%4)`), not the lane's B column, and `d2/d3` (the m16 padding rows) are dropped;
* row strides are 16 B wider than the data (144 B): a 16 B multiple, and nine 16-B segments a row put `ldmatrix`'s eight rows on eight
  distinct bank groups.

## 2. The correctness proof (all six cases, every element)

`tools/verify.cu` against a host f64 reference over the same nibbles/scales (tolerance `2e-3*|ref| + 2e-3`, the fp16 output's rounding):

| case | mismatched | worst abs err |
|---|---|---|
| m 8, n 64, k 256 (the record's own 512-element case) | **0 / 512** | 3.2e-3 |
| m 8, n 256, k 1024 | **0 / 2048** | 9.8e-4 |
| m 8, n 64, k 2304 | **0 / 512** | 7.6e-3 |
| m 8, n 256, k 2304 | **0 / 2048** | 7.6e-3 |
| m 1, n 64, k 256 | **0 / 64** | 2.8e-3 |
| m 3, n 192, k 512 | **0 / 576** | 1.4e-3 |

* **determinism**: the same call twice is bit-identical in every case (0 differing halves);
* **row invariance**: each row launched at m = 1..8 is bit-identical to that row at m = 8 (0 differing halves);
* **against the scalar kernel** (`fp4_gemm_sk_kernel`, same data): 0 elements outside `3e-3*|ref| + 3e-3` — the two sum in a different
  order, which the draft side allows; the bytes of a reply do not depend on this kernel;
* the staged arm's *first* landed revision staged only rows 0..3 of A (a 4-warp block stages the 8-row tile in one pass, a 2-warp block
  does not): the check caught it as exactly half the elements wrong, which is why the staging is now `for (i = tid; i < 8*SEGS; i +=
  blockDim)`. `tools/` carries the fixed file.

## 3. Speed, both regimes (the draft's six projection shapes, one of each = 39.5 MB)

**Isolated (the weights stay in L2 between reps — the bench the earlier records used):**

| shape | staged | scalar (8x1) |
|---|---:|---:|
| n 6912 k 2304 | 30.7 us 275.3 GB/s | 73.7 us 114.7 |
| n 2304 k 6912 | 36.9 us 229.4 | 62.1 us 136.3 |
| n 4096 k 2304 | 16.4 us 305.9 | 48.5 us 103.4 |
| n 2304 k 4096 | 24.6 us 203.7 | 38.9 us 128.8 |
| n 1024 k 2304 | 12.3 us 102.0 | 16.4 us 76.5 |
| n 2304 k 9216 | 51.2 us 220.3 | 79.6 us 141.7 |
| **one of each** | **172.1 us 229.4** | 319.2 us 123.7 |
| **a proposal (x6)** | **0.90 ms** | 1.68 ms |

**Cold — eight distinct copies of each shape so every proposal reads 208 MB from DRAM (`tools/cold.cu`):**

| shape | staged | scalar |
|---|---:|---:|
| n 6912 k 2304 | 60.7 us 139.3 GB/s | 82.7 us 102.3 |
| n 2304 k 6912 | 73.3 us 115.4 | 68.2 us 124.0 |
| n 4096 k 2304 | 36.6 us 137.1 | 52.4 us 95.6 |
| n 2304 k 4096 | 43.2 us 116.0 | 43.7 us 114.8 |
| n 1024 k 2304 | 23.3 us 53.9 | 19.2 us 65.1 |
| n 2304 k 9216 | 91.2 us 123.6 | 84.1 us 134.1 |
| **one of each** | **328.3 us 120.3** | 350.4 us 112.7 |
| **a proposal (x6)** | **1.97 ms** | 2.10 ms |

The budget was 0.9-1.1 ms; the cold read is 1.97. That is the failing element.

## 4. Why cold is 120 and not 240: the ablation

Measured on this kernel, cold, at the final configuration (`raw/ablations.txt`):

| build | GB/s cold | reading |
|---|---:|---|
| full kernel | **120.3** (cold harness) / 120.6 (in-loop ablation build) | — |
| the decode replaced by a raw nibble store (the weight load stays live) | **152.6** | the decode is 21 % |
| the bare strided read at this kernel's parallelism (72 blocks x 4 warps, 64-B chunks, no smem/barrier/mma) | **288** | the pattern and the warp count are not the limit |
| the decode's table + scale folded to a constant | 278 | **invalid** — the weight loads become dead and the compiler drops them |

So the two terms are: the decode (~21 %) and **the consume structure** — one barrier, one `ldmatrix.x4`, one `ldmatrix.x2` and one
`mma` a 16-k tile, per K-block — which holds the read at ~152 GB/s where the bare pattern does 288. The variants tried to move it, all
cold, all worse or equal (`raw/variants.txt`):

* warps 1/2/4/8 cold: 133.7 / 132.2 / 125.6 / 141.8 GB/s — four warps is the landed value (a two-warp block needs two passes of the
  x staging, which the correctness check caught as half the rows);
* K-block 32 / 64 / 128 cold: 150.3 / 250.9 / 120-126 GB/s — a 32-k block is half (the per-block consume is amortised over a quarter
  of the bytes);
* prefetch 1 / 2 / 4 / 6 / 8 / 12: flat within 3 % from 4 up (the loads are not the latency limit);
* **split-K** (1/2/4/8 warps a tile over contiguous k ranges, a fixed-order shared-memory sum, so 4-16x the warps): 103-126 GB/s —
  more warps do not help, the stream count per warp is already enough;
* **super-block staging** (the x tile staged for 512 k, the barrier once a super-block, the B tile warp-private so only `__syncwarp` in
  between): 94-124 GB/s — barriers are not the cost either;
* **burst loads** (256 B a weight row per visit instead of 64 B): 114 GB/s.

The pieces that are left as the next 1.6x: cut the per-K-block consume by keeping B in registers and building the fragment with
`__shfl` instead of `ldmatrix` (no smem, no `__syncwarp`), and cut the decode by writing the fragment order directly from the table.
Both are inside the kernel; neither is a tuning of it.

## 5. SASS (cuobjdump; ncu absent)

`ptxas`: **63 registers**, 0 spill stores/loads, 1 barrier, 27,136 B shared. The unrolled K-block body (3 prefetched blocks x 8
16-k tiles):

| opcode | count | what |
|---|---:|---|
| `HMMA.16816.F32.BF16` | 24 | the m16n8k16 bf16 mma, fp32 accumulate |
| `LDSM.16.M88.4` | 24 | `ldmatrix.x4` — the A fragment |
| `LDSM.16.M88.2` | 24 | `ldmatrix.x2` — the B fragment |
| `HMUL2` | 48 | the dequant: `mul.rn.bf16x2` a weight byte, 16 a K-block, plus the scale pair |
| `LDG.E.128` | 43 | 16 B a lane of x and of nibbles |
| `STS.128` | 16 | the A and B tiles into shared |

## 6. What this changes, and what is handed over

* **Build**: `build d30e6cc2` on node 2 -> `rexl3-serve` sha256 `c36a4730722c13d4ed95bfdd7733fdafe3c7fbf3ba64b343498b60fc3c129579`,
  engine `d30e6cc26242fd5eac96e1f0b76e69a2fb719de2` (LAB build), capped 2,200 MHz.
* **Proposal arithmetic**: the draft's weights 2.10 -> 1.97 ms, so the 8-bit proposal 4.35 -> ~4.22 ms (+3 % on a 32 ms round, not the
  +3.7 % of the budget). No claiming cell was re-run: the serving arm needs the integration lane's pick + survival curve, which is not
  on this worktree.
* **The in-situ arm is handed over with commit `d30e6cc2`**: `gb_fp4_linear` now takes the staged arm for bf16 x at m <= 8 on
  128-k/32-column blocks, so any binary built from this commit runs it; the acceptance (product equal, determinism, row invariance)
  should be measured against the full head as the earlier record did.
* The scalar kernel remains the fdraft's claim and the fallback (fp16 x, other shapes).

## 7. State

Engine `dq8` at `d30e6cc2` (one commit: the kernel + the dispatch + the header note), the crate builds on node 2, no server started,
GPU idle under the unchanged 2,200 MHz cap, node 1 untouched, nothing default-flipped outside `gb_fp4_linear`'s decode branch.
