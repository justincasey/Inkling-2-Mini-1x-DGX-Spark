# dflash2-fp4-mma: the fp4 kernel's remaining 2x is x amplification, not weight bandwidth (gate `dflash2-fp4-mma`)

Engine `65e4e6b0` (`dq8`), node-2, 2,200 MHz cap. **Result: fail — the tensor-core kernel was not written tonight; the ablations say
what it must remove, and it is not the weight read.** No speed claim; the bf16 and 8-bit drafters remain the shipped options and
`SPEC=dspark` stays the default.

## Rank, floor, diagnose

Rank: the draft's 36 projections are 45 % of the 4.43 ms proposal (`2026-11-29-dflash2-propose-range`: fp4 ~1.9-2.1 ms). Floor: 196 MB
of nibbles + 12 MB of scales at 240 GB/s = **0.87 ms**. Achieved: **123.6 GB/s isolated** (1.5 ms), ~104 in situ; the 8-bit path reads
the same kind of data at 200 GB/s.

**The ablation that changes the diagnosis** (`raw/ablations.txt`, the six projection shapes, one boot, /tmp copies of the kernel — the
tree is untouched):

| build | total | GB/s | reading |
|---|---:|---:|---|
| the shipped sk kernel | 320.6 us | 123.2 | — |
| decode table replaced by a constant | 301.6 us | 130.9 | **the LUT read is 6 %** |
| x load + conversion replaced by a constant | **78.0 us** | **505.9** | **the x path is 76 %** |
| both (the compiler folds the loop: not interpretable) | 60.9 us | 648.7 | discarded |
| the classic kernel (x staged in shared memory, the LUT) at m = 8 | 2,567.9 us | **15.4** | 8x redundant weight reads + 144 barriers |

So the 2x left is neither the table (6 %) nor the weight bytes: at 8 rows a lane holds 8 B of weights and **256 B of x** a chunk — the x
window is re-read 32x across the lanes and every column group, and each value is converted again for every row. The weight stream is
only a quarter of what the kernel moves.

## What the tensor-core shape must remove, and its budget

Dequantising each 32-value block against its E8M0 scale into bf16 (exact: an E2M1 value times a power of two is a bf16 exactly) and
running one `mma.sync` bf16 16x8x16 a tile (2,048 MACs an instruction, fp32 accumulate) removes both terms the ablation isolated: x is
read once into A fragments (16 rows x 16 k) instead of 32x, and the fma issue falls 16x. Expected: **0.9-1.1 ms** (the byte floor 0.87),
proposal **~3.1 ms** (weights 1.0 + head 1.5 + the small kernels 0.5 + gaps 0.3), depth-5 round **~34.7 ms**, `bench.py` mean4 **~86**.

The pieces it needs, in order: (1) the dequant into the mma fragment layout — E2M1 bytes to bf16 pairs through the shared table, staged
by `stmatrix`/`ldmatrix` (a lane's 8 B of nibbles cover 16 k of one n, the B fragment wants 8 n x 16 k a tile, so a 128-bit nibble load
a lane plus a shared transpose); (2) m16 with 8 real rows, m16n8k16 with K-blocks of 32 or 64, 4 or 8 warps a block; (3) the
accumulation order changes (allowed for a draft): the acceptance re-measured against the full head, expecting the bf16/8-bit figure
(within 0.006 at p1).

## The variant table already measured (the scalar shape, `raw/variant-search.txt`)

8x1 123.6 GB/s (champion, 106 registers), 4x4 127.3 (233 registers), 4x2 121.9, 16x1 121.2, 8x2 115.0, 12x1 108.6; in situ 8x1's
proposal 4,430 us against 4x4's 4,651. The narrow `[1024, 2304]` shape is launch-bound (16.4 us for 1.22 MB at both 8x128 and 4x256).

## The mma prototype tried here, and why it did not land (measured)

A direct `m16n8k16` kernel (one warp an n8 tile, a lane's B = 2 bytes of its column dequantised through the shared table times the
block's E8M0 scale, A = the lane's four x values of row l/4, fragments built in registers, no shared staging) compiles and runs, is
**wrong on 192 of 512 elements** in one pass (the B n index is l/4 while C's column is 2*(l%4); the +8 k half and the m16 padding rows
each need their own handling), and **slower than the scalar kernel even so: 90.1 GB/s against 123.2** (438.3 us against 320.6 on the six
shapes, `raw/ablations.txt`). Without staging the x reads become four uncoalesced 16-bit loads a lane and B is read four times a column:
the same amplification the ablation found, in different instructions. **The staged shape is the work** — 128-bit x loads into shared
memory, `ldmatrix` into the A fragment, the dequant written to shared for B, one barrier a K-block — and its budget is the 0.9-1.1 ms
in the section above. That is the handover this record leaves.

## State

No engine change in this item (the ablations were built from /tmp copies of the kernel); worktree `dq8` clean at `65e4e6b0`; no server
started; GPU idle under the unchanged 2,200 MHz cap; node 1 untouched.
