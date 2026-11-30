# dflash2-proposal-graph: the proposal's host gaps, measured before anything is graphed (gate `dflash2-proposal-graph`)

Engine `7c135bfc` (the claiming engine plus the first-round pick fix), node-1, 2,200 MHz cap, `SPEC=auto DRAFT_PICK=auto DRAFT_QUANT=8`,
one prose request of 256 tokens, `nsys profile -t cuda,nvtx --cuda-graph-trace=node --delay 18 --duration 30`. Raw: `raw/nsys-proposal.txt`.

## Verdict: the gaps are NOT attributable from this capture — the engine emits no NVTX ranges

The premise (~448 us of host gaps over ~170 launches inside the proposal burst) cannot be confirmed or refuted by nsys on this engine: the
round is marked with host-clock marks (`REXL3_ROUND_TRACE`) and **no NVTX range anywhere**, so the report can sum launches over the whole
30 s but cannot say which of them belong to the proposal rather than the trunk's window.

What the capture does say, over 30 s and one 256-token reply (about 107 rounds):

| API | calls | avg | total |
|---|---:|---:|---:|
| `cudaStreamSynchronize` | 690 | 5.27 ms (median 0.60 ms) | 3.63 s |
| `cudaGraphLaunch` | 131 | 1.87 ms | 0.245 s |
| `cudaLaunchKernelExC` | 28,636 | 3.99 us (median 2.38) | 0.114 s |
| `cudaLaunchKernel` | 18,676 | 4.67 us (median 2.85) | 0.087 s |
| `cudaMemcpy` | 1,482 | 49.7 us (median 6.8) | 0.074 s |
| `cudaGraphInstantiate` | 4 | 9.81 ms | 0.039 s |

44,000 launches over ~107 rounds is ~420 launches a round for the WHOLE round; at 2.4-4 us a launch the host's own launch time is 1.0-1.7 ms
a round, which is the same order as the proposal's 6.9 ms - so the 400-700 us figure for a ~170-launch burst is *plausible* and remains
unmeasured. The window's graphs are already in use (131 graph launches), so the machinery a proposal graph would need exists.

## Why the graph was not built here

`Draft::propose_batch_scored` (shared by four families) is a single 300-line body that interleaves the host uploads, the launch sequence and
the readback. The launch sequence itself is a pure chain with no host branching (`head.forward`, `glue::topk_valid`, `glue::small_linear_f16w`,
`dflash2::selector_walk_ragged`; the only host decision, the restricted head, is made before the launches), so a graph keyed by
`(sequences, head rows, use_sub)` with the uploads kept outside and the readback after is feasible — but it needs that function split into
three phases across a shared file, then the four gates (bit-identical draft logits and ids on a fixed prompt, determinism, row invariance,
73/73 reply identity), and none of that fits the remaining budget of this run. **Recorded, not attempted**: a half-captured proposal path is
worse than an eager one.

## What to do next, in order

1. NVTX ranges around the proposal (`nvtxRangePushA("dflash2_proposal")` before the uploads, pop after the launch chain) — one helper and two
   calls, no behaviour change; then re-run this capture and the 448 us figure becomes a number instead of an estimate.
2. Only then the graph: split `propose_batch_scored` into upload / launch / readback, capture the launch phase into `WindowGraphs` keyed by the
   proposal shape, replay after the uploads, and run the four gates plus the reply-identity gate.

## State

Server stopped; GPU idle at 2,190 MHz under the unchanged cap; node 2 untouched (the head-list lane owns it).
