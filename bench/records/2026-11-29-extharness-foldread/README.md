# extharness-foldread: the proposal's 1.5 ms read is a 6-bit EXL3 launch at the floor (gate `extharness-foldread`)

Engine `9f4fcbea46ee7687f72297bf073210e8491d9640` (the baseline tree; nothing changed). **Result: fail — the premise does not hold: there is no
68.3 GB/s read to fix.** ALL stays at 70.89.

## The identification

The proposal's biggest single launch is **1,508.7 us**, and its demangled form settles what it reads:

```text
linear_kernel<(int)12, (int)2, (int)8, (int)1, (int)1>   grid 1571 x 1 x 1
```

`K2 = 12` is **six bits** (`K2 = 2 x bits`), `grid 1571 = 201,088 / 128`, and `linear_kernel` is the **EXL3** kernel
(`csrc/exl3_linear.cu:224`; the bf16 path is `lin_narrow_kernel`/`lin_wide_kernel`, `csrc/inkling2_linear.cu:152,187`). So that launch is a
6-bit, 201,088-wide EXL3 layer: **347.5 MB in 1.5087 ms = 230 GB/s** — the node's measured ceiling is 240 GB/s (P6.0's bf16 stream and the
unembed's own 234 GB/s). It is at the floor, not at a third of it.

The 103.0 MB bf16 `fold_W` is *not* that launch: the folded Markov head's reads are the `slim_pick_kernel` (48 CTAs) and `slim_scan_kernel`
(197 CTAs, 197 x 1,024 = 201,728 columns) pair, seven times a proposal, 15-60 us each — ~0.38 ms for the 103 MB, i.e. ~270 GB/s, also fine
(`raw/proposal-kernels.txt`).

So the "68.3 GB/s" was 103.0 MB divided by the time of a 347.5 MB read: the arithmetic, the kernel's identity and its template widths all
disagree with it. **There is no mis-tiled bf16 fold GEMV to speed up, and no bit-exact kernel change here can beat 230 -> 240 GB/s.**

## What the measurement does say about the 1.5 ms

It is a full-vocabulary 6-bit read per proposal, so the only ways to shrink it are the ones already ruled out or deferred:
the hot vocabulary (deferred for leakage), or a smaller drafter head (a different model). A kernel rewrite cannot.

## The list as it now stands

1. ~~Draft fold read~~ — closed by this record (already at the floor).
2. **Draft weight bytes**: the MTP's 0.22 GiB of bf16 weights read every proposal = 236 MB / 240 GB/s = 0.98 ms; a 4-bit sidecar copy reads
   ~0.25 ms, i.e. **-0.73 ms**, draft-only and reply-safe (the target verifies). This is now the best remaining step item.
3. **Draft narrow-GEMM tiles** (their w8tile): -0.36 ms claimed, bit-identical in their 48/48.
4. **Tree potential**: the lab dump of the drafter's top-k per position; gate added accepted tokens / added row >= 0.18.

With (2) and (3) at -1.09 ms: 70.89 x 31.22/(31.22 - 1.09) = **73.5**, so the acceptance lever (4) is needed for 76.8 regardless.

## State

No engine change; worktree clean at `86b04e9a` (= `9f4fcbea`'s tree) on `glue-fusion`. Server not started; GPU idle at 2,190 MHz under the
unchanged cap; node 2 untouched.
