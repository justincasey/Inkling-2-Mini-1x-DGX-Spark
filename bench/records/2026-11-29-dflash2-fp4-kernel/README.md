# dflash2-fp4-kernel: the 4-bit draft's GEMV as a bandwidth kernel (gate `dflash2-fp4-kernel`)

Engine `093224e7` (a LAB build of the pinned `59d08a9c`; one commit on `dq8` on top of the quant wiring), node-2, GPU SM clock
capped at 2,200 MHz (applied by every build, test and start), TP1, bootstrap profile, `DROP_CACHES_EVERY_S=0`. Raw outputs under
`raw/`, the tools under `tools/`.

**Result: the kernel is fixed and the path is now head-bound.** `fp4_gemm_kernel`'s decode shape read the draft's nibbles at **11
GB/s**; the new `fp4_gemm_sk_kernel` reads them at **124-127 GB/s** (11x) and the 4-bit proposal falls **34,510 -> 4,430 us** (7.8x),
with the isolated cosine unchanged at **0.992964** and the acceptance at position 1 moved 0.7076 -> **0.7096** (0.7310 as stored). The
draft's weights now cost ~2 ms of a 4.43 ms proposal; the target's unembed and the selector's codebooks are the other 2.3 and do not
move with the draft's precision.

## 1. Rank, floor, diagnose

Rank: the whole 34.5 ms of the 4-bit proposal was the draft's 36 projections (`raw/prof-4.txt`: `fp4_gemm_kernel` 7,236 launches at
**715.5 us**). Floor: 196 MB of nibbles + 12 MB of scales at 240 GB/s = **0.87 ms**; the same kind of data through
`fp8_gemm_sk_kernel` moved at **200 GB/s** (42.4 us a launch, `raw/prof-8.txt`), so a kernel of that shape should reach 1.5 ms.

Diagnosis, from the SASS (`cuobjdump --dump-sass`, `raw/fp4-sass.txt`): the E2M1 table `kE2M1` was a `__constant__` array indexed by a
**per-thread** value (`nib`, `byte >> 4`), so every lookup was a `LDC` whose address is not warp-uniform — the constant cache replays
once per distinct address, up to 32 a warp. That is the 19x: the kernel is not bandwidth-starved, it is serialized on a 64-byte table.
The rest of its shape is latency, not bandwidth: grid `(n/32, 1)`, one warp a column, an x tile staged through shared memory with two
`__syncthreads` a 32-input tile (144 a call at k=2304), and a 32-deep dependent fma chain a thread.

## 2. The fix

`fp4_gemm_sk_kernel` takes the shape `fp8_gemm_sk_kernel` has, for this format's scale cell (one scale a row per 32 inputs):

* eight warps a block, a warp a column, a lane **16 inputs** — half a scale cell, so a lane's 8 bytes of nibbles are 8-byte aligned,
  its two x words pair one to one with its weight bytes, and the scale byte is one `__ldg` a lane-chunk;
* the k loop in **registers**: no shared x tile and **no barrier but the decode table's** (one a block);
* the 32 lanes' partial sums are **one warp shuffle tree**, a fixed order, so a row's bits do not depend on `m`;
* the decode is a **256-entry `float2` table in shared memory** (one read a weight byte, two cycles a non-uniform index at worst; the
  values are built arithmetically from the nibble's sign/exponent/mantissa, not from a constant array), and the classic kernel takes the
  same table for its `m > 8` path (the context absorb) so no path keeps the serialized lookup.

The values are the same E2M1 bits multiplied by the same E8M0 scale, and the per-tile chain (`dot16`, then `acc = dot * scale + acc`)
is the classic kernel's; what moves is the order the k range is summed in (one thread over the whole range before, a 16-input window a
lane and then a tree now) — the trade the fp8 kernel's two shapes already make.

## 3. The variant search (same boot, the draft's six projection shapes, `raw/bench-variants.txt`)

| variant (warps x columns) | GB/s of the six shapes | registers | a proposal (in situ) |
|---|---:|---:|---:|
| the classic kernel (`(n/32,1)`, 2 B a lane, `LDC` table) | **11.2** | 64 | 34,510 us |
| 8 x 4 | 127.3 | 233 | 4,651 us |
| 4 x 2 | 121.9 | 192 | — |
| 16 x 1 | 121.2 | 106 | — |
| **8 x 1 (champion)** | **123.6** | **106** (2 blocks an SM) | **4,430 us** |
| 8 x 2 | 115.0 | 192 | — |
| 12 x 1 | 108.6 | 106 | — |

4x4 is 3% ahead on the isolated bench and behind in situ, and it takes 233 registers (one block an SM); 8x1 is the default.

## 4. Verification

| check | result |
|---|---|
| isolated cosine, 4 bits, 8 rows (the new kernel) | **0.992964** (the classic kernel's own figure) |
| the same, twice | 0.992964 / 0.992964 — deterministic |
| isolated cosine, 4 bits, 128 rows (the classic path, shared table) | 0.992997 (unchanged) |
| a host f64 reference against the new kernel (m 8, n 64, k 256, every element) | **0 mismatches** of 512 |
| the harness, 4 bits, 513 blocks: position 1 acceptance | **0.7096** (0.7310 as stored, 0.7076 before) |
| the harness: proposal / round at 8 rows | **4,430 us** / 41.51 ms |

## 5. What is left, in arithmetic

A proposal is now: the draft's weights **~2.0-2.2 ms** (196 MB of nibbles + 12 MB of scales, measured 96 GB/s in situ against the
kernel's 124 isolated: the five `[1024, 2304]` projections make only 128 blocks an SM wave and read at 76 GB/s), the target's unembed
**347.5 MB** (6-bit EXL3, ~1.45 ms at 240) and the selector's two codebooks **206 MB** (~0.86 ms), plus attention and the selector.

* To reach a **~2 ms proposal** the head and the codebooks must fit in ~1.1 ms: the codebooks at 4 bits are 103 MB (-0.43 ms) and a hot
  list over, say, 32k of the 201,024 codebook rows cuts the head to 55 MB (-1.2 ms) — together ~2.1 ms, i.e. at DSpark's 3.25 only if
  both land.
* The kernel's own gap to the floor (0.87 ms) is arithmetic, not bandwidth: at 8 rows every value costs one fma and one x conversion,
  and half a shared-table read, so ~2.5 lane-operations a value — the tensor-core shape (dequant to bf16 in shared memory, then one
  mma a 16x8x16 tile) would be the next 2x and is a new kernel, not a tuning of this one.

## 6. The round at depth 5-7 (window(d) as the wiring measured it, the new proposal)

| d | window | + 4-bit proposal | + 8-bit (4.43) | + as stored (5.98) |
|---:|---:|---:|---:|---:|
| 5 | 31.6 | **36.03 ms** | 36.03 | 37.58 |
| 6 | 34.1 | **38.53 ms** | 38.53 | 40.08 |
| 7 | 38.5 | **42.93 ms** | 42.93 | 44.48 |

The harness's own depth sweep with this kernel: 1..8 rows 74.6 / 81.1 / 79.5 / 80.3 / **84.0** / 80.7 / 79.9 tok/s
(`raw/wire-q4-sk.txt`). It does **not** beat DSpark's recorded mean4 91.438, so no paired serving run: the 4-bit proposal (4,430 us)
is within 2% of the 8-bit one (4,347 us) — the half of the weight bytes the 4-bit form saves is what the fp4 kernel's lower rate
(96 against 200 GB/s in situ) gives back, and both are head-bound. The kernel work is what the item asked for and is where it stops
paying until the head or the codebooks move.

## State

Engine worktree `dq8` clean at `093224e7`; no server was started for this item (the harness is the instrument); GPU idle under the
unchanged 2,200 MHz cap; node 1 untouched.
