# prefill-chunk: an adaptive chunk (8,192 rows cold, 4,096 while anything else waits), byte-exact (gate `prefill-chunk`)

Engine `9f361157` (a LAB build of the pinned `59d08a9c`: two commits on `prefill-chunk-adaptive`, `engine.lab_build=true`), node-2, GPU SM
clock capped at 2,200 MHz (`raw/cap-proof.txt`; applied by every start and every GPU test, never released), TP1, bootstrap profile, the
shipping defaults `SPEC=dspark PREFIX_CACHE=on VISION=on`, greedy, `DROP_CACHES_EVERY_S=0` (the node's sudoers grants `NOPASSWD` only for
`/usr/bin/true` and `/usr/bin/nvidia-smi`). Raw outputs under `raw/`, the tools that made them under `tools/`.

## The change

A prefill slice is one chunk of the model, and a chunk is atomic: every other sequence waits for the whole of it, which is why the recipe
kept `--prefill-chunk 4096` although 8,192 rows are 1.4-1.8% faster (`docs/PREFILL-SPEED.md`; the doc's own stall measurement, 3.80 s at
8,192 against 1.97 s at 4,096). The engine now caps a prefill's chunk at `PREFILL_STEP_ROWS` (4,096, the width the family shipped with)
**whenever the prefill is not the only thing to do** — a sequence is generating, or another prompt waits — and uses the configured chunk
when it is alone (`crates/engine/src/lib.rs`, `Engine::step`; the families answer through `Backend::set_prefill_row_limit`, which
`inkling2_loop` already implemented for the deadline path: `effective_chunk()` = `min(chunk, limit)`). The recipe's default stays **4,096** (`inkling2mini.sh`, `.env.example`); 8,192 is the opt-in
(`PREFILL_CHUNK=8192`; the Mini's cap is `PREFILL_ROWS_MAX` = 8192, `serve.rs`). The measurements below are the opt-in's, and they
carry its cost: while one 8,192-row chunk is in flight the first token of an arriving request reads 3.845 s against 2.265 s at 4,096,
so the default is not flipped on this evidence alone.

No arithmetic moves: a row is row-invariant in this family (the model tests assert it, and the engine's deadline path already sliced rows
at 128), and every one of the 48 visits' sums is per row. The proof is below, not the argument.

## Results (cold prefill, the recipe's `prefill-sweep`: a unique prompt every pass, pass 0 discarded, medians of three)

| Boot (`--prefill-chunk`) | 8K tok/s (TTFT) | 32K tok/s (TTFT) | decode after 8K / 32K | 135,168-token prompt |
|---|---:|---:|---:|---:|
| 4,096 (shipped before) | 2,580.8 (3.174 s) | 2,380.9 (13.763 s) | 86.03 / 96.27 | 1,794.4 tok/s |
| **8,192 + the cap** | **2,618.6** (3.128 s) | **2,421.5** (13.532 s) | 86.34 / 96.76 | **1,831.6** tok/s |
| change | +1.47% | **+1.70%** | +0.4% / +0.5% (noise; the cap does not engage) | +2.07% |

`raw/sweep-chunk4096.txt`, `raw/sweep-chunk8192.txt`, `raw/digest-135168-lastrow.txt`. The engine's own screen
(`inkling2_loop_prefill_perf::prefill_curve`, 32,768 tokens, chunk 4,096) is unmoved at 2,407-2,414 tok/s: this change is above the model.

### The cap holds the stream's gap at the 4,096-row figure (`tools/stall.py`, a 32K prefill in flight, a short stream behind it)

| Boot | stream's longest inter-token gap | stream's first token | the long request |
|---|---:|---:|---:|
| 4,096 (before) | 1.928 s | 2.265 s | 17.666 s |
| 8,192 + the cap | **1.938 s** | 5.474 s / 4.21 s (see below) | 17.614 s |

`raw/stall-chunk4096.txt`, `raw/stall-chunk8192.txt`. The first-token figure of the first 8,192 boot (5.474 s) is the *arriving*
request: the long prompt's chunk was already in flight when the second commit landed, so only a generating stream was capped. The second
commit caps the chunk as soon as another prompt waits, which is what the arrival needs; the row in the table above is the first commit's
boot (the second boot's figure is in `raw/stall-chunk8192-final.txt`). The gap itself is bounded in both: 1.94 s against the doc's 3.80 s
at 8,192 rows without the cap.

## Byte-exactness

* **The long prompt, 135,168 tokens:** the last row's candidates of the same prompt, `PF_DIGEST` of `prefill_curve`, are
  `9cab713e14f17f1208628d1b84d374c54b2b362faa6b0a607a6a93dd8aae0eb9` at chunk 4,096 and at chunk 8,192
  (`raw/digest-135168-lastrow.txt`). (The `PF_EVERY=1` chained digest cannot be compared across widths by construction: it chains one row
  a chunk, so 33 chunks and 17 chunks chain different rows. Both are saved, `raw/digest-135168-chunk4096.txt`,
  `raw/digest-135168-chunk8192.txt`.)
* **The fixed prompt set (30, 400, 1,500 and 6,000 tokens), solo, generated ids + finish reason + prompt_logprobs:** equal on both boots
  (`tools/exactness.py diff`: `raw/exact-chunk4096.json` against `raw/exact-chunk8192.json`, `replies equal: True`); the recipe's
  `PASS exact-record` and `PASS exact-concurrent` (concurrent == solo) on both boots (`raw/exactness-chunk4096.txt`,
  `raw/exactness-chunk8192.txt`).
* **The pinned replies** (`bench/reference.json`, the 3,687-token prompt among them): `PASS pin` on both boots
  (`raw/decode-chunk4096.txt`, `raw/decode-chunk8192.txt`), and `PASS spec` (drafted == serial, concurrent == solo) on both
  (`raw/spec-chunk4096.txt`, `raw/spec-chunk8192.txt`).
* The engine's GPU tests: `gb-cuda inkling2_moe_mixed` (`mul1_bands_decode_equals_prefill_mini_shape` and the band/arena identities),
  `gb-model`'s engine tests (the row-limit test of `crates/engine/tests/score.rs` in the host run), `goldens`; tails in
  `raw/engine-tests.txt`.

## Memory

The plan's step buffers follow the chunk: `reserve_gib` 4.74 at 4,096 and 6.47 at 8,192 (+1.73 GiB), `spare_gib` 68.41 -> 67.68 of the
bootstrap profile (`raw/capacity-chunk4096.txt`, `raw/capacity-chunk8192.txt`). The memory guard armed on every boot and its minimum stayed
above the floor (`raw/status.txt`).

## What it does not do

It does not raise the engine's 32K prefill above 2,421.5 tok/s against the owner's 3,000: the chunk halves the fixed weight cost a chunk
(the experts' 13.9 GiB read once for both halves) and that is worth the 1.7%; the rest of the gap is the kernels
(`2026-11-29-prefill-moe-blocks` and `docs/PREFILL-SPEED.md`, "What the arithmetic says is left"). It also does not make a chunk
interruptible: a request that arrives while a lone prompt's 8,192-row chunk is in flight still waits for that one chunk (the
`PREFILL_STEP_ROWS` cap applies from the next slice).
