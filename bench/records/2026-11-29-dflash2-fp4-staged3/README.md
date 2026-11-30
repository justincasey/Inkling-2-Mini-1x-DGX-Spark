# dflash2-fp4-staged3: the consume was taken out of the k loop and it does not lift the cold read — six structural arms, the best is 129.6 and the warm/cold split is the finding (gate `dflash2-fp4-staged2` continuation)

Engine `d30e6cc2` (`dq8`), node-2, 2,200 MHz cap, `NODES` explicit, `DROP_CACHES_EVERY_S=0`. Raw numbers under `raw/`, the two arms this
item built under `tools/`.

**Result: fail on the cold gate (>= 160 GB/s), and the failure is now attributed.** The landed staged m16n8k16 kernel reads the draft's
weights at **120.3 GB/s cold** (1.97 ms a proposal) and **229.4 GB/s warm**; five structural arms aimed at the per-K-block consume were
built and measured cold, and the best of them reaches **129.6** — none reaches 160, so no in-situ arm is justified and the claim (prose
70.6, ALL 75.63) stands untouched. What the measurements do establish: the consume is not the limit (removing B's shared round trip
and the barrier entirely, or halving the consume per weight byte, both make it slower), the issue rate is not (10 % of the budget),
MLP is not (prefetch 4..12 flat), the decode is not (21 %), the barrier count is not (a barrier a 512 k is no better) and per-row
contiguity is not (256-B bursts are no better). What is left is **resident warps**: 6 an SM for n = 2304, 6 dependent chains of ~400
cycles per 3 KB of weights — the arithmetic of that is ~100-120 GB/s, i.e. the measurement.

## 1. The two arms this item built (both correct, both slower)

**The shuffle arm** (`tools/shfl_arm.cu`), the design the handover named: B's fragment in registers through `__shfl_sync`, A straight from
x, **no shared memory and no barrier in the k loop** (the only shared object is the 1 KB decode table). The mapping is exact and cheap
because a lane's four 32-bit nibble words *are* the four 8-byte groups of its 16 B: for a 16-k tile, destination lane (n = l/4, j = l%4)
needs byte `(t&1)*8 + j` of word 0/1 (or 2/3) of source lane `4*(l/4) + (t/2)`, so **two shuffles a tile** (not the four a word that a
naive transpose would cost), then a byte extract, one table read and one `mul.rn.bf16x2` — the fragment lands where the mma wants it.

| | cold | warm |
|---|---:|---:|
| landed m16n8k16 (staged B, ldmatrix) | **120.3 GB/s** | **229.4** |
| shuffle arm, 4 warps (pre 1 / 2 / 4) | 58.1 / 57.6 / 58.8 | 127.7 |
| shuffle arm, 8 warps | 61.5 | 124.0 |

It is right on the first pass (5760/5760 against the f64 reference at 4 and 8 warps, pre 1 and 4; determinism and row invariance
bit-identical; 40-55 registers, 0 spills, 1 KB smem, one `BAR.SYNC` for the table). It is **2x worse**. The reason is A: without a
staged x tile, a lane must read `x[nrow][k0+2j, +1]` and the +8 pair itself — 4-byte words, twice a 16-k tile, 8 rows spread over 32-B
sectors — which is the record's original x amplification in its purest form, ~8-16x the x bytes. Removing B's shared round trip is
real and buys back less than that costs.

**The wide consume arm** (`tools/wide_arm.cu`): two n8 tiles a warp, one `ldmatrix.x4` serving both tiles' B fragments (the two 8-row
blocks laid back to back), the A tile cut to 8 rows with the m16 padding rows pointed at a zero block, so the consume per weight byte
halves. 109.9 GB/s cold (197.9 warm) at 4 warps: worse, because a warp owning 16 columns halves the grid — 36 blocks for n = 2304 over
48 SMs is under one block an SM. That is the useful negative: consume-per-byte is not what the cold read pays.

## 2. The whole arm table (cold, one of each of the six shapes; `raw/arms.txt`)

| arm | cold | GB/s |
|---|---:|---:|
| burst loads (256 B a weight row per visit) | 304.7 us | 129.6 |
| split-K, 4 warps a tile over contiguous k | 312.2 us | 126.5 |
| super-block (x staged per 512 k, one barrier a super-block) | 318.5 us | 124.0 |
| **landed m16n8k16** | **328.3 us** | **120.3** |
| scalar `fp4_gemm_sk_kernel` | 350.4 us | 112.7 |
| wide consume (2 tiles a warp) | 359.3 us | 109.9 |
| K-block 64 | 379.9 us | 103.9 |
| shuffle arm | 641.6 us | 61.5 |

Every arm that removes something from the per-K-block consume (barriers, shared traffic, per-byte cost) lands at or below the landed
kernel. The three that are marginally above it (bursts, split-K, super-block) each change *how the stream is issued*, not how much work
the loop does.

## 3. The reading that fits all of them

Per K-block a warp's chain is decode (shared table) -> store -> barrier -> `ldmatrix` -> eight dependent `HMMA`: ~350-400 cycles. For the
draft's shapes there are 72 blocks (n = 2304) over 48 SMs, i.e. **6 warps an SM**, and six 400-cycle chains for 3 KB of weights an SM
gives 100-120 GB/s at 2.2 GHz. Issue is 10 % of the budget (74 instructions in ~1100 cycles), so nothing in the loop body explains it;
what explains it is the number of independent chains.

That makes split-K the only lever, and its ceiling here is arithmetic: at k = 2304 a 4-way split gives 4-5 K-blocks a split, so the
prologue, the prefetch fill and the fixed-order reduction eat what the extra warps give (126.5 measured). A shape with a longer k per
split — or a persistent kernel that keeps 24 warps an SM with the k range split *within* a tile's accumulator — is the next thing to
measure; both are a different kernel, not a tuning.

## 3b. The k-split-inside-the-accumulator configuration, measured with the landed decode

The one arm still open after the first pass was the persistent kernel with k split inside a tile's accumulator at 24 warps an SM. Its
required configuration — one n8 tile a block, SPLIT warps over contiguous k ranges, a fixed-order shared-memory sum — is exactly the
split-K arm, and it had only been measured with the float decode. Rebuilt with the landed bf16 decode (`raw/ksplit-bf16.txt`):

| configuration | warps an SM (n = 2304) | cold |
|---|---:|---:|
| split 8, 64-k block, pre 2 | 48 | **124.8 GB/s** |
| split 4, 64-k block, pre 6 | 24 | 119.3 |
| split 4, 64-k, pre 2 | 24 | 110.0 |
| landed kernel (no split) | 6 | 120.3 |

**Eight times the resident warps buys 3.7 %.** The SM's sustained strided-read-with-consumption rate is not warp-limited, so a persistent
kernel that re-arranges the same work over the same warps has no ceiling above ~125-130 — not the 160 the in-situ arm needed. The
k-split does not change any product (a row's partials are summed split 0..N-1 in order, fixed) and the arm passes the same
`verify.cu` at 4 and 8 splits.

The persistent kernel remains the next item, with its design written down in `raw/ksplit-bf16.txt`: a work queue of (tile, k-range) items
over 24 warps an SM, one prologue a launch, the partials in a workspace reduced by a second fixed-order kernel. Its expected ceiling is
this table's 124.8 plus the prologue amortisation, i.e. 130-140 — which is a reason to stop tuning this shape, not to build it.

## 4. What is handed over, and the state

* **Engine `d30e6cc2` is the landed change** (the staged kernel + the dispatch in `gb_fp4_linear` for bf16 x at m <= 8 on 128-k/32-column
  blocks; the scalar kernel is the fallback). Nothing else moved: no serving default, no `SPEC`, no `DRAFT_PICK`.
* **To the integration lane** (`its engine 856e3267 + this kernel`): the merged build, the boot-alternated arms and the acceptance
  (product equal within tolerance, determinism, row invariance) — the arms are unchanged by this item, and the expected effect on the
  proposal is 4.35 -> ~4.22 ms, i.e. +3 % on a round, not the +3.7 % a 1.0 ms weight read would have given.
* No server started, GPU idle under the unchanged 2,200 MHz cap, node 1 untouched, `NODES=node-2` on every command.
* The claim stands: prose 70.6 geomean, ALL 75.63.
