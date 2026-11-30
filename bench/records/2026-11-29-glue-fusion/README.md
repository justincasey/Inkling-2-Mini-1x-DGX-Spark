# glue-fusion: the loop controller's gain and forget in one launch, byte-exact (gate `glue-fusion`)

Engine `45747cedc4fd9114f3919ec3a11457466a0d1803` (a LAB build of the pinned `59d08a9c`, `engine.lab_build=true`,
`REXL3_INKLING2_LOOP_GLUE=gainforget`), node-1, GPU capped at 2,200 MHz (applied by every start and every GPU test, never released), TP1,
bootstrap profile, shipping defaults `SPEC=dspark PREFIX_CACHE=on VISION=on`, greedy, `DROP_CACHES_EVERY_S=0` (the node's sudoers grants
`NOPASSWD` only for `/usr/bin/true` and `nvidia-smi -lgc 2200,2200`; the guard armed and enforced its floors on every boot either way). Every
number below is a measured `nsys` kernel statistic, a measured step (the engine's own replay harness) or a `bench decode` metric; nothing is
derived except where a line says so. Raw outputs under `raw/`.

## What landed

One fusion, behind one switch, default off:

- `REXL3_INKLING2_LOOP_GLUE=gainforget` — the loop controller's `gain` and `forget` (`hdn . W_gain^T`, `hdn . W_forget^T`, the same `hdn`,
  `RANK` 64, `hidden` 2,304) run as **one launch** (`linear_pair` → `gb_inkling2_lin2`, `csrc/inkling2_linear.cu`). `lin_narrow2_kernel` is the
  narrow decode kernel's own body (`narrow_body`, factored out, not copied) with `blockIdx.z` picking the weight and its epilogue, so every output
  tile is the block `(x, y)` of that matrix's single launch: the same mma chains, the same k order, the same rounding point — the bits of the two
  launches. A controller chain drops from five launches to four (pair-norm, `down`, `gain`+`forget`, blend). Above 64 rows `linear_pair` makes
  the two launches the wide kernel needs, so prefill is untouched.

Engine commits: `628a88d6` (the fusion), `45747ced` (the tree as built: the one-block chain experiment below added and then reverted, the changes
note kept). `changes/unreleased/inkling2-loop-glue-fusion.md`.

## Exactness

| evidence | result | raw |
|---|---|---|
| `mini_linear_pair_equals_two_launches`: `linear_pair` vs two `linear` calls, every element of both outputs, 7 shapes (k 64/2,304/4,608/9,216 × n 64/2,304/4,608 × 1/8/16/64 rows) | bit-equal everywhere | `raw/cuda-ops-tests-{off,on}.txt` |
| `mini_loop_controller_glue_fusions_are_byte_exact`: a controller at 1, 8 and 64 rows, fusion off vs on, **all six stages** (`pair`, `hdn`, `gain`, `forget`, `blend`, `out`) | bit-equal | same |
| `mini_loop_controllers_equal_the_oracle_on_the_real_weights` (the pack's 48 real controllers, layers 6-17 × q/k/v/mlp) with the switch ON | identical summary line to OFF: 4 bf16 flips against the oracle, blend worst 1.05e-3 of rms, normed output worst 0.6737 bf16 steps, 1.888 % of elements differ | `raw/cuda-ops-oracle-fused.txt` |
| `engine-test host` (gb-model `families::inkling2` + `inkling2_loop`, gb-cuda `inkling2`, gb-server `formats::inkling2`, `inkling2_format`) | 146 + 25 + 1 + 18 passed, 0 failed | `raw/engine-test-host.txt` |
| `engine-test goldens` (attention, ops, MoE, vision kernel hashes) | 2 + 1 + 1 + 1 passed, 0 failed; the drafter golden is skipped because the Small's pack is not on node-1 | `raw/engine-test-goldens.txt` |
| the server, switch ON: `bench spec` (drafted == serial, concurrent == solo) | **PASS** | `raw/on-spec/` |
| the server, switch ON: `bench cache` (cached == uncached) | **PASS** | `raw/on-cache/` |
| the server, switch ON: `bench decode`'s `pin` gate (all 2,048 generated tokens == `bench/reference.json`, pinned from the pinned engine) | **PASS** | `raw/on-decode/gates.txt` |
| one 3,687-token/128-token request, ids and reply text, OFF vs ON | identical ids, identical `text_sha256` `0f82aca6…` | `raw/one-request-{off,on}.json` |

The reply of the pinned engine, of the lab engine with the switch off and of the lab engine with it on is the same bytes: the fusion changes no
element of any stage it touches, and no reply.

## The step, one row (the engine's replay harness, no drafter, no profiler)

`decode_step_timing` (`crates/model/tests/inkling2_loop_graphs.rs`, `LOOP_PROFILE_STEPS=100 LOOP_PROFILE_ROWS=1 LOOP_PROFILE_CTX=3800
LOOP_PROFILE_MODE=graph`): 100 replayed one-row windows after 5 discarded, at 3,800 positions, the median in microseconds, one process a boot.

| run | OFF | ON (`gainforget`) |
|---|---:|---:|
| 1 | 19,061 | 19,065 |
| 2 | 19,067 | 19,031 |
| 3 | 19,056 | 19,052 |
| mean of 3 | **19,061.3** | **19,049.3** |

`raw/step-timing-ab.txt`. Attribution is `nsys` (this engine tree has no `scripts/ops_dev.sh`; `REXL3_INKLING2_LOOP_TIMING=1` logs the
host time of a window, not a kernel's). Three more pairs on the same code paths (a build that also carried the rejected chain kernel, switch off) gave OFF
19,048 / 19,080 / 19,070 and ON 19,023 / 19,010 / 19,045. Over the six boots a side: **OFF 19,063.7, ON 19,037.7, −26 us (−0.14 %)**. The
run-to-run spread of one side is about ±15 us, so the step alone puts the fusion at roughly a tenth of a percent: the nsys table below is what
resolves the mechanism.

The 2026-11-29 baseline record's step is 19,410.5 us, a `nsys` window span (the profiler costs about +1.4 % on this shape: the unprofiled step
was 19,146 us there); this session's unprofiled OFF step is 19,061 us on the same node and boot config.

## The step's kernels, per window (nsys, the same request on both sides)

`nsys profile -t cuda,nvtx --cuda-graph-trace=node --delay 25 --duration 20 --kill none`, one 3,687-token prompt, 128 tokens, `one_request.py`;
`nsys export --type sqlite`, then `tools/kernel_rounds.py` (the 2026-11-29 qkv-baseline record's parser, unchanged). Both profiles kept 38
windows of 3-5 rows (median span 30.88 ms OFF, 31.02 ms ON — the drafted shape, whose row mix differs between two sessions, so only the
rows below are the controlled comparison).

| kernel | OFF launches/window | OFF us/launch (its row blocks) | OFF us/window | ON launches/window | ON us/launch (its row blocks) | ON us/window |
|---|---:|---|---:|---:|---|---:|
| `lin_narrow_kernel` 288 (gain, forget) | 192 | 4.22 | **1,033.9** | — | — | — |
| `lin_narrow2_kernel` 288 (gain+forget) | — | — | — | 96 | 8.61 | **783.9** |
| `pair_kernel` | 96 | 3.23 / 3.23 / 3.23 | 289.2 | 96 | 3.30 / 3.23 / 3.20 | 302.5 |
| `blend_kernel` | 96 | 3.04 / 3.01 / 3.14 | 303.5 | 96 | 3.07 / 3.01 / 3.17 | 296.1 |
| `select_kernel` | 48 | 11.58 / 11.62 | 571.0 | 48 | 11.71 / 11.71 | 576.3 |
| `mix_raw_kernel` | 72 | 6.75 / 6.66 / 6.75 | 513.8 | 72 | 6.85 / 6.75 / 6.78 | 516.6 |
| `conv_kernel` | 96 | 4.16 / 4.35 / 4.19 | 443.0 | 96 | 4.16 / 4.32 / 4.16 | 442.4 |
| all rows of the table | 2,879.9 | — | 48,463.5 | 2,783.9 | — | 48,399.4 |

`raw/nsys-kernel-table-{off,on}.txt` (full tables). The gain+forget rows are the controlled pair: 96 chains a window in both runs (4 streams ×
24 message visits), two launches each OFF and one each ON. **Per chain 10.77 us → 8.17 us (−2.6 us); per window 96 launches fewer and 250 us of
summed kernel time fewer** (the table's launches a window 2,879.9 → 2,783.9: −96 launches, −3.3 % of the window's kernels).

What that buys at the step, and why so little: the window is a graph replay whose launches overlap (PDL), so a launch's *duration* is mostly its
wait for the predecessor and only a fraction of it is the step's serial time. The measured worth of one launch removed from a serial chain here
is 0.5-2 us, not the 4-6 us its median shows — removing 96 launches a window (of which 48 are on the two main-stream chains, the other 48 on the
K/V lanes that run in parallel and never reach the critical path) moved the step by 26 us, i.e. about 0.5 us a launch.

## `bench decode`, c = 1, one boot a side (the same binary)

| kind | OFF | ON |
|---|---:|---:|
| prose | 52.238 | 52.659 |
| code | 128.658 | 128.259 |
| structured | 88.19 | 88.61 |
| json | 97.653 | 98.054 |
| **mean of the four** | **91.685** | **91.896** |
| c = 4 / c = 8 | 113.764 / 134.214 | 113.342 / 135.815 |

`raw/off-decode/`, `raw/on-decode/`. This metric does not resolve the change: three OFF boots on the same code in this session span 91.508,
91.705 and 91.685 (mean4), because a c = 1 drafted run's acceptance rate wanders (0.53-0.55) and with it the window mix. The record's baseline
figure (93.139 mean4, 52.742 prose) is one such run from its own session; on this node and boot config the same code measures 91.5-91.7.

## Rejected: the whole chain in one block (measured, then reverted)

The next candidate was the whole controller chain of a one-row window in **one block** (`gb_inkling2_loop_chain1`, engine `15869f78` + `a14af185`,
reverted in `c7e0ec8a` + `45747ced`): the block keeps the pair-norm's and the blend's column-per-thread layout (`H / 8` threads, the same reduction
trees) and the narrow linear's m16n8k16 chains (segment `w` of `2 * hidden` in warp `w`, `k = 64` in two ascending 32-wide chunks, the blend of a
tile computed by the warp that owns the tile). It was **byte-exact** (`mini_loop_controller_glue_fusions_are_byte_exact` at 1 row: `out` and `blend`
bit-equal) and **26 % slower**: step 24,033 / 24,028 us vs 19,051 / 19,062 OFF, twice, on both switches (`chain` and `all`). One block cannot
stream the three matrices a row needs (1.18 MB `down` + 2 × 295 KB `gain`/`forget` = 1.77 MB): the five launches spread that over 8 blocks
(`down`) and 288 one-warp blocks (`gain`, `forget`) and reach about 140 GB/s, the one block reaches about 18 GB/s. The chain must stay multi-block,
and a multi-block chain cannot fuse across the row-wise kernels (pair-norm, blend: one block a row) and the column-group kernels (`down`, `gain`,
`forget`: 8 and 288 blocks) — the pair-norm's output is the whole row and the blend needs all `hidden` columns of both products.

## The other candidates, and why they are not shipped

- **conv + residual update**: already fused in this engine. `conv_kernel` writes the residual (`Residual { p, a, p_out }`), 96 launches a
  window, one a conv; there is no commit launch in the window (`conv::commit` fuses into the same kernel). Nothing to remove: measured OFF 4.2 us
  a launch over 96 launches.
- **router logits + select**: the logits (`lin_narrow_kernel` 16, n = 128 experts, k = 2,304) are 16 column-group blocks; the selection reads all
  128 logits of a row (`select_kernel`, 1 block, 48 launches, 11.58 us). Fusing them needs a grid-wide sync (a cooperative launch), which a graph
  replay of 2,800 nodes and this PDL chain do not take. The alternative — one block that computes the whole 128-wide logit row with 16 warps, one
  tile each and the four segments in order (the wide kernel's documented order, so the same bits) and then selects in the same block — is exact
  and would remove the launch, but the select's 11.6 us is nearly all its PDL wait, so by the measured worth of a launch it would buy about 1 us a
  visit. Left for a lane that can measure it.
- **pair-norm into the MLP `dest` mix** (the ticket's (a)): exact by construction — `mix_raw_kernel` already holds the mixed row in registers with
  the pair-norm's own 8-column layout and reduction tree, so the pair-norm's `rms(dest)` is a sumsq over those registers and only `rms(msg)` needs
  a read. Not shipped: `mix_raw_kernel` serves all three mixes of a visit (the 4-message mix, the attention `dest` mix and the MLP `dest` mix) and
  the epilogue would sit in the hot path of each; at the measured 0.5-2 us a launch it is worth about the same as this record's fusion, and it
  needs its own exactness pass. **Not blocked by a rounding point** — the trees already agree — blocked only by the value of a launch.

## State after the run

`./inkling2mini.sh stop`: server stopped, guard gone, the GPU holds nothing of ours; the 2,200 MHz cap remains applied (`Graphics`/`SM` 2190 MHz
at rest). Node 2 was not touched. `git -C ~/projects/rexl3-inkling2-loop-glue status`: clean at `45747cedc4fd9114f3919ec3a11457466a0d1803` on
branch `glue-fusion`.
