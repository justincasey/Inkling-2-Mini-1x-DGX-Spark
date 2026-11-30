# dflash2-head-codebooks: the proposal's remaining cost, measured — two of the four premises do not hold (gate `dflash2-head-codebooks`)

Engine `65e4e6b0` (a LAB build of the pinned `59d08a9c`; on `dq8` on top of the fp4 kernel), node-2, GPU SM clock capped at
2,200 MHz, TP1, bootstrap profile, `DROP_CACHES_EVERY_S=0`. Raw outputs under `raw/`, tools under `tools/`.

**Result: fail — the goal (head + codebooks to ~1.1 ms) was not reached, and the measurements say two of its four steps should not be
built as scoped.** Measured tonight: the selector's codebooks are **not** streamed (their 206 MB is the table's size), so the 4-bit
codebook step is worth **~13 us of a 4,430 us proposal**, not 430; and the narrow `[1024, 2304]` projections are **launch-bound**,
not wave-bound (16.4 us for 1.2 MB at both block sizes). The draft head (the one real lever) could not be *attributed* in the profile,
and a hot list for it cannot be built or its coverage measured on this node without a generic multilingual corpus — so no list was
built (the leakage rule forbids making one from the harness's prompts).

## 1. The codebooks: a gather, not a stream — item 1 is not worth building

`raw/prof-4.txt` (nsys of the whole harness run, 153 proposals): the selector is **`walk_kernel`, 153 launches (one a proposal), 26.9
us** — it gathers the `pred`/`succ` rows of the top-16 candidates and walks them (`draft.rs`'s `selector_walk_ragged`), it does not read
`[201024, 256]`. The table's 206 MB is its *size*; its *per-proposal read* is a few hundred kilobytes. Quantising those two tensors to 4
bits would save ~13 us (0.3% of the proposal) and add a dequantising gather kernel; **not built, on that measurement.**

## 2. The narrow projections: launch-bound, not wave-bound — item 4 has no cheap fix

The five `[1024, 2304]` projections read at 76.5 GB/s. Two launch shapes, one boot (`tools/bench.cu`, `raw/bench-narrow.txt`):

| shape | blocks x threads | time | GB/s |
|---|---|---:|---:|
| 8 warps a block | 128 x 256 | 16.4 us | 76.5 |
| 4 warps a block | 256 x 128 | 16.4 us | 76.5 |

1.22 MB at 240 GB/s is 5 us: the launch is 3-5 us of it and the tail the rest, so no block size moves it (a column split would, and it
would put the scale/accumulation split in the kernel — a tensor-core-shape item, as the item allows). Ten such launches are **0.05 ms**
of a proposal.

## 3. The head: `1.45 ms` is byte arithmetic, not an attribution — and that is the prerequisite

347.5 MB of 6-bit unembed at 240 GB/s is 1.45 ms, which is where the 2.1 + 1.45 + 0.86 decomposition came from. The profile does not
show it: the only launch with the head's block count is `epilogue_kernel` **grid (786, 1), 28.3 us, 2.2 launches a proposal** (63 us a
proposal), and the EXL3 gemms in the run have the target's small grids (`linear_kernel` (3,4)/(8,4), `gemm_kernel` (3,4)); 103-347 MB
cannot pass in 28 us. So either the head is already gather-based (top-K rows), or its read is inside a kernel this table merges with the
target's own forward — and the harness runs the target too, which is why the per-launch table cannot separate them.

**The next step is an attribution, not a list**: a CUDA range around `propose_batch_scored` (or `--spec dflash2` under nsys with a
NVTX-style range) to price the proposal's own span, before a hot list is built for a cost nobody has measured.

## 4. The hot list: the machinery exists, the measurement does not — item 2 not built

* `Draft::restrict_vocab(head, token_ranges)` + `SubHead` + `vocab_strips` + `remap_ids` are already in `draft.rs` and **already on the
  DFlash2 proposal path** (the same `Draft` type; `propose_batch_scored` remaps through `sub` when it is set), so wiring a list to this
  drafter is a handful of lines. The blocked part is the *list* and the *coverage claim*.
* The leakage rule ("never from the evaluation prompts or their outputs") is satisfied by a generic corpus tokenised by the **target's**
  tokenizer (`/tokenize` on the server) — the harness's nine prompts are held out for the coverage measurement, which is exactly the
  split the item asks for.
* What node 2 does not have is a **multilingual** held-out corpus. The item's acceptance ("their 64K list left ~3% of drafts on
  German/Polish/Chinese; ours must report the same number") needs those prompts; building them from the only text on this node (the
  English C4 slice the harness uses, `bench/tools/c4_data`) would report the English number as a multilingual one. **Not claimed.**

If the head is confirmed at 1.45 ms, the list's value is: 32k rows of 201,024 → 55 MB → 0.23 ms, proposal 4.43 → **~3.2 ms**, round at
depth 5 31.6 + 3.2 = **34.8 ms** and depth 7 38.5 + 3.2 = **41.7 ms**; the harness's depth-5 figure (84.0 tok/s today) would rise to
~90, which is still short of DSpark's 91.4 mean4 (its own 8-row window is cheaper). That arithmetic is what the next item buys, and it
is worth doing only after §3's attribution says the 1.45 ms is really there.

## 5. What is unchanged

The fp4 kernel state is verified at this engine: isolated cosine 4 bits **0.992964** (unchanged), harness acceptance position 1
**0.7096**, proposal **4,430 us**, round 8 rows 41.5 ms (`raw/wire-q4-final.txt`). Replies are untouched (no reply-path code changed).

## State

Engine worktree `dq8` clean at `65e4e6b0`; no server was started for this item (the harness is the instrument); GPU idle under the
unchanged 2,200 MHz cap; node 1 untouched.
