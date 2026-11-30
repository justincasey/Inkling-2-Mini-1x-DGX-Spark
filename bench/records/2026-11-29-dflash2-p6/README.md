# dflash2-p6: the DFlash 2 drafter's proof of value on node 1 (gate `dflash2-p6`)

Engine `8ba2ea4252c7ce0c2e05d4ffcfbfaad4c1df3a4d` (a LAB build of the pinned `59d08a9c`, `engine.lab_build=true`), node-1, GPU capped at
2,200 MHz (applied by every start and every GPU test), TP1, bootstrap profile, `SPEC=dspark PREFIX_CACHE=on VISION=on`, greedy. Every number
below is measured on this node; nothing is estimated unless the line says so. Raw outputs under `raw/`.

## Verdict

**P6.0's gate is not met, on cost, before acceptance can be judged — and the acceptance is unmeasured because the forward is not ported.**
DFlash 2 is **bf16**, and one proposal must stream every layer weight once: **784.1 MB, measured at 3,250-3,269 us (240 GB/s)** on node-1 through
the engine's own bf16 linear at one row. That is the *floor*, with no attention, no selector, no logits and no unembed — and it is already the
whole of what DSpark's proposal costs today (measured 3,249.5 us, `raw/dspark-proposal-graph.txt`). The round arithmetic Main set
(18.7 ms root + 3.4 ms a row + the proposal ≤ 49 ms) therefore needs a proposal ≤ 3.1 ms at eight rows; the floor alone is over it.

What that means for the owner's number: **DFlash 2 as released cannot reach mean4 100 on this node**, not because of its acceptance (unknown),
but because its bf16 weights alone cost a third more than the round's whole proposal budget. The obvious repair is the one the pack's own
drafter already took — quantise the draft (DFlash 2's 784 MB → ~200 MB at 4 bits = ~0.85 ms, which is how DSpark's 3-layer EXL3 drafter fits),
and only then does the acceptance question decide. That is a different piece of work from the port as scoped (P6.0 says bf16, no quantisation).

## What matched, and what did not

**Taps: matched exactly, nothing to add.** DFlash 2's `dflash_config.target_layer_ids` is `[5, 23, 41, 48]`; the engine's Inkling 2 Mini
drafter is already built for exactly those four features — the input partial `P` entering visits 5, 23 and 41 and the final-norm output at
visit 48 — as `inkling2_loop::model`'s `tap_of` (set from `target_layer_ids`, four taps ending at the final norm, `config.rs` validates it) and
`dspark::mini::{TAPS = 4, TAP_ROW}`. The checkpoint agrees: `fc.weight` is `[2304, 9216]` = 4 x 2304. So the target side needs no change; the
existing per-visit tap copy fills exactly DFlash 2's input.

**Architecture: a different drafter, not a checkout of DSpark's.** From `config.json` + the tensor inventory (`raw/dflash2-inventory.json`) +
the released reference (`dflash/model.py` of z-lab/dflash, the code the checkpoint's `sglang_inkling_dflash2.py` patch calls into):

| | the engine's Mini DSpark drafter | DFlash 2 |
|---|---|---|
| layers / attention | 3: 2 sliding (1024) + 1 global | **5, all sliding_attention, window 2048** |
| heads | 24 q / 8 kv, dim 128 | **32 q / 8 kv, dim 128** |
| MLP width | 9,216 | **6,912** |
| convs | one `sconv` per attention/MLP path (static, kernel 4) | **two-tap *dynamic* grouped convs** on both paths: `base_kernel [2, 2, 2304]`, `kernel_projection [576, 2304]`, group 16 (144 groups), kernel 2 |
| head | Markov chain head (`markov_w1/w2`, `f_rnn`, rank 256) | **candidate selector**: `hidden_projection [256, 2304]`, `predecessor_codebook`/`successor_codebook` `[201024, 256]`, top-16, softcap 30 *after* the correction, chained position to position |
| unembed | the target's EXL3 unembed, **folded** at load with `hidden_out` (one 347 MB read a step) | **no `hidden_out` and no fold**: each proposal runs the target's unembed over 8 rows |
| block | 8 rows `[anchor, mask x 7]` | 8 rows `[anchor, mask x 7]`, `mask_token_id` **200056** |
| vocab for the top-16 | 200,058 (the unpadded vocabulary; the rest is `-inf`) | **201,024** (the patch sets `valid_vocab_size` to the padded width) |

The two genuinely new kernels a port needs are therefore (a) `_grouped_dynamic_convolve` — `out[t, c] = sum_{o=0,1} (base[half][o, c] +
dyn[t, o, group(c)]) * in[t - o, c]`, causal, with `dyn = kernel_projection(in)` split into its two halves before and after the attention/MLP —
and (b) the selector's 16-candidate chain; everything else is the layer stack the engine already runs for DSpark at a different geometry
(`inkling2_dspark.cu` kernels are per-shape template parameters).

## What was measured

1. **The inventory** (`raw/p6-tests.txt`, `raw/dflash2-inventory.json`): 81 tensors, 990.0 MB, all BF16, every shape the config's — asserted
   by `dflash2_checkpoint_inventory` (`crates/model/tests/dflash2_p6.rs`), which is the loader's first step and needs no GPU. Weights streamed
   by one proposal: **784.1 MB** (the 205.8 MB of codebooks are only read at the 16 candidates x 8 positions).
2. **The proposal's weight-read floor** (`dflash2_proposal_weight_bandwidth`, the same 784.1 MB as one bf16 linear, n 170,164 x k 2,304, one
   row, the engine's narrow kernel, 6 launches with the first discarded): **3,257 us median of 5 (3,250 us best), 241 GB/s**. Two runs of the
   pair of tests: 3,269 and 3,257 us. The node's bf16 streaming ceiling is therefore ~240 GB/s — the same rate the engine's 6-bit unembed
   reaches (347.5 MB in 1,483 us = 234 GB/s), so this is the hardware's number, not a kernel's.
3. **What the current drafter's proposal costs, for scale** (`raw/dspark-proposal-graph.txt`, from the server trace of
   `2026-11-29-glue-fusion`'s `raw/` — 41 proposal graphs, 131 nodes each): **span 3,249.5 us median**, of which the folded-unembed read is
   1,519.6 us and the drafter's own linears are ~700 us (342.6 + 205.9 + 59.2 + the small ones). That 3.25 ms is the budget a DFlash 2 proposal
   would have to fit inside, and DFlash 2's weights alone (784.1 MB, read once a proposal) are an order of magnitude more bytes than the Mini
   DSpark drafter's EXL3 weights, which is why the existing proposal fits and this one does not.

## The gate

| gate | required | measured |
|---|---|---|
| prose acceptance, per position | >= 0.27 | **not measured** — no DFlash 2 forward (see below) |
| an 8-row round | <= 49 ms | 18.7 + 3.4 x 8 + proposal; the proposal's **floor alone is 3.26 ms**, so the round is **49.2 ms at zero compute**, and realistically 51-53 ms |
| mean4 at 100 tok/s | — | not reachable from this cost at any acceptance the release's own tables suggest (3.90 tokens/round on MT-Bench, 201024-vocab bf16 drafter on an H200) |

## What remains (the port, precisely)

Not attempted in the time this item had, and why the acceptance is unmeasured:

1. **Loader**: 81 bf16 tensors, its own layout — `fc`/`hidden_norm`/`norm`, 5 x (norms, q/k/v/o + q/k norm, gate/up/down, 2 convs), selector.
   The inventory and its asserts are written (`crates/model/tests/dflash2_p6.rs`); the device mapping is not.
2. **Two new kernels**: the grouped dynamic causal conv (144 groups x 16 channels, 2 taps, `base` static + `dyn` from a 576-wide projection)
   and the selector (a 16-candidate chain with two 201,024 x 256 codebooks, softcap after the correction). The draft's own layers can reuse
   `inkling2_dspark.cu`'s shapes at 32 heads / 6,912 inter / window 2,048 — but the engine's DSpark path is compile-time 3 layers with a global
   layer and a Markov head, so the layer stack is a new module, not a flag.
3. **The engine side**: taps are already right (visit 5/23/41 partials + the final norm); the block mask token must be 200056 (the engine's
   DSpark uses its own), the top-16 must be over all 201,024 columns (the engine masks the padding at 200,058), and the unembed per proposal is
   the target's EXL3 launch over 8 rows with no fold (1.5 ms), or a fold of DFlash 2's own selection — not available, it has no `hidden_out`.
4. **Then** the acceptance table (per position, prose and code via `bench spec`), and only then can the 0.27 gate be read.

## State after the run

Server never started for this item (the measurement runs under `/tmp/rexl3-gpu.lock`); `./inkling2mini.sh status`: down, GPU idle, 2,190 MHz
under the unchanged 2,200 MHz cap. The checkpoint is on node-1 at `~/models/Inkling-2-Mini-DFlash2` (990 MB, revision `4f9088ea`). Engine
worktree clean on branch `glue-fusion`; the only addition is `crates/model/tests/dflash2_p6.rs` (one inventory test, one `#[ignore]` lab
bench) — no serving path changed, nothing behind a switch to leave on.
