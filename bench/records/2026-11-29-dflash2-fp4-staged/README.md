# dflash2-fp4-staged: the staged fp4 mma was not built tonight — the handover, the fragment-map facts and the budget (gate `dflash2-fp4-staged`)

Engine `65e4e6b0` (`dq8`), node-2, 2,200 MHz cap. **Result: fail — the staged kernel is not written; the claim is unchanged and the
board stays where the 8-bit scalar arm puts it.** No cell was re-run with a kernel that does not exist, and the claiming arms
(`SPEC=auto DRAFT_PICK=auto`) need the integration lane's pick + survival curve, which is not on this worktree.

## What is measured and stands (the scalar arm)

| item | measured |
|---|---|
| fp4 scalar kernel, isolated (six projection shapes) | **123.6 GB/s** (8x1, 106 registers, two blocks an SM); 4x4 127.3 at 233; 4x2 121.9; 16x1 121.2; 8x2 115.0; 12x1 108.6 |
| in situ | ~104 GB/s; a proposal **4,343-4,442 us** (8-bit), 4,430 (4-bit) |
| the ablation that justifies the mma | **x amplification is 76 %** of the scalar kernel (320.6 -> 78.0 us with x constant), the decode table 6 % (301.6), the weight bytes a quarter of what it moves; the classic smem-staged shape at m=8 is 15.4 GB/s |
| prose, per depth (8-bit vs as stored) | d3 86.8 vs 84.1, d5 84.2 vs 82.0, d8 80.1 vs 77.6; proposal 5,981 -> 4,343 us; p1 acceptance −0.0117 (inside 0.03) |

## The fragment-map facts the prototype established (what the staged kernel must get right)

The one-pass prototype (registers as fragments, no staging) was wrong on **192 of 512** elements and **slower than the scalar kernel
even so (90.1 GB/s against 123.2)**. Both failure modes are diagnosed:

1. **B's n index is `l/4`, C's column is `2*(l%4)`.** For `m16n8k16`, lane `l` holds B[n = l/4][k = 2j, 2j+1]` and
   `B[n = l/4][k = 2j+8, 2j+9]` with `j = l%4`, but the fp32 accumulator that same lane receives is
   `C[row = l/4][col = 2j], C[..][2j+1], C[row = l/4+8][..]`: the store must use the **C columns** (`2j`, `2j+1`), not the lane's B
   column. That was the column-4/5 gap in the 512-element check.
2. **A's four registers** are `(row r, k 2j/2j+1)`, `(row r+8, same k)`, `(row r, 2j+8/2j+9)`, `(row r+8, ...)` — i.e. the k+8 pair is a
   *separate* register, and at m=8 the two `r+8` registers are zeros (the m16 half-waste is real: half the mma's rows are padding).
3. **Without staging the amplification only moves**: x becomes four uncoalesced 16-bit loads a lane and B is read four times a column
   (each of the four lanes of a column loads the same 8 bytes). That is why the prototype is slower, and it is the reason the staged
   shape is the work rather than the mma instruction.

## The staged design and its budget

Per block: 8 warps (or 4), a warp an n8 tile; per K-block of 32 or 64:
* **x** read once, 128-bit loads, into shared memory as bf16, then `ldmatrix` (x4, transposed for A's k-major layout) into the four A
  registers a lane;
* **B** dequantised from the nibble bytes (one 128-bit load a lane covering 32 k of a column) through the 256-entry float2 shared table,
  times the block's E8M0 scale (exact: an E2M1 value times a power of two is bf16), written to shared as bf16 in the n8 x k16 tile layout
  and read back with `ldmatrix` so each lane gets its B fragment;
* **one `__syncthreads()` a K-block** (the write-all/read-all boundary), one mma a 16x8x16 tile, fp32 accumulate;
* store from the C columns (`2j`, `2j+1`) for rows `0..min(m,8)`.

Budget, unchanged from the ablation: **0.9-1.1 ms** (byte floor 0.87 for 196 MB + 12 MB) → proposal **~3.1 ms** → round **~32.2 ms**
→ **+3.7 % on every cell** (ALL 75.63 → ~78.4, prose 70.6 → ~73.2, which clears 76.8).

## What the next lane inherits

`tools/bench.cu` (the six-shape isolated bench) and `tools/hostref.cu` (a host f64 reference over m=8, n=64, k=256, every element) run
against a copy of `fp4_linear.cu` in a scratch directory in ~3 s a build: the loop to converge in. The two gates to keep: isolated
>= 200 GB/s and in-situ weights <= 1.2 ms; then the acceptance re-measured against the full head (expect the bf16/8-bit figure, within
0.006 at p1), determinism, row invariance, and products equal to the scalar kernel's (the summation order may differ).

## State

No engine change; `dq8` clean at `65e4e6b0`; no server started; GPU idle under the unchanged 2,200 MHz cap; node 1 untouched; nothing
default-flipped; the scalar arm remains the claim.
