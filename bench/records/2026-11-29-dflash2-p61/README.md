# dflash2-p61: the DFlash 2 port, Phase A not completed (gate `dflash2-p61`)

Engine `9f4fcbea46ee7687f72297bf073210e8491d9640` (lab build of the pinned `59d08a9c`), node-1, 2,200 MHz cap. **Result: fail — stopped inside
Phase A, no acceptance measured, and none guessed.**

## What is done

- The checkpoint (P6.0, `2026-11-29-dflash2-p6`): 81 bf16 tensors, 990.0 MB, 784.1 MB streamed a proposal, every shape asserted against the
  config by `crates/model/tests/dflash2_p6.rs` (that is the loader's first step: the inventory).
- The reference semantics, read from `z-lab/dflash`'s `dflash/model.py` (the code the checkpoint's `sglang_inkling_dflash2.py` patch calls into),
  and written down in `2026-11-29-dflash2-p6`'s README: the block `[anchor, mask x 7]`, `noise_embedding` = the target's raw embedding rows,
  `target_hidden = hidden_norm(fc(taps))`, the layer order (`norm -> attention_conv.prepare -> q/k/v (+q/k norm, rope) -> attention over
  [context K/V | block K/V], non-causal within the 2,048 window -> o_proj -> attention_conv.finish -> residual`, then the same for the MLP with
  `mlp_conv`), the selector's 16-candidate chain, and the greedy accept rule (the longest prefix where the draft equals the target's argmax,
  then the bonus).
- The taps: DFlash 2's `[5, 23, 41, 48]` is exactly what the engine's Mini drafter already captures, and the engine's own dump
  (`REXL3_INKLING2_LOOP_DUMP`) hands them out as `hidden[5], hidden[23], hidden[41], h_final` plus the target's `logits` — the P6.1
  measurement vehicle needs no new engine plumbing (`raw/dump-layout.txt`).

## What remains (precisely)

1. **Device mapping of the 81 tensors** — `fc`, `hidden_norm`, `norm`, 5 x (2 norms, q/k/v/o + q/k norm, gate/up/down, `attention_conv.{base_kernel,
   kernel_projection}`, `mlp_conv.{...}`), `candidate_selector.{hidden_projection, predecessor_codebook, successor_codebook}` — into `DevBuf`s
   (bf16) and host arrays (the two 201,024 x 256 codebooks, 206 MB).
2. **The forward.** No CUDA kernel needed for a Phase A number: q/k/v/o, gate/up/down, `fc`, `hidden_projection` are bf16 `linear` calls on the
   engine's kernel; the per-head q/k norms are `glue::rmsnorm` at width 128 with 32 rows; rope, the two-tap grouped dynamic conv, the
   bidirectional 2,048-window attention, the selector chain and the top-16 are small enough to do on the host in the test (8 block rows), and
   the per-layer context K/V (`k_proj`/`v_proj` of `target_hidden`) is cached once a chunk.
3. **The drive loop** for the acceptance number: per round, `prefill_chunk` of the 8-row block with the dump on (it returns the taps and the
   target's logits), the draft forward, the greedy accept prefix, `commit`, and the per-position acceptance counters.
4. **Phase B** (4-bit draft, proposal <= 1.2 ms) and **Phase C** (`--spec dflash2`) untouched.

## Why it stopped here

The forward is a several-hundred-line test-side port; the budget of this item went to the P4.0 closure Main asked for in the same message (the
sketch screen, `2026-11-29-cert-head`), which returned a decisive number. Writing the forward and then reporting an acceptance that had not been
run twice would be worse than reporting this state: **no acceptance number exists for DFlash 2 on this node.**

## State

Server not started; GPU idle at 2,190 MHz under the unchanged cap; node 2 untouched; engine worktree clean on branch `glue-fusion`.
