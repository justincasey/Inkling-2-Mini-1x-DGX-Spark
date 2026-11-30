# dflash2-quant-fix: the 8/4-bit draft's weights were packed empty (gate `dflash2-quant-fix`)

Engine `0712c6d8` (a LAB build of the pinned `59d08a9c`; one commit on `dq8`, whose base `db812088` is the DFlash2 serving wiring on
top of `90b89271`), node-2, GPU SM clock capped at 2,200 MHz (applied by every build, test and start; never released), TP1,
bootstrap profile, greedy, `DROP_CACHES_EVERY_S=0`. Raw outputs under `raw/`, the tools that made them under `tools/`.

**Result: fixed, and the path now serves.** The 8-bit and 4-bit drafts answer within 0.006 and 0.023 of the as-stored bf16 draft at
position 1 (a 0.7310 baseline), where both were **0.000 at every position of 513 blocks**. Four defects, in the order they were hit:

1. `load_linear` packed the quantised forms from a device copy of the weight **before the pipelined loader thread had filled it** —
   every quantised weight was all zeros. (The isolated check and the harness disagreed because they read different sources.)
2. `--spec dflash2` **refused to boot**: the structural check bounded the draft's `target_layer_ids` by the target's layer count,
   while the Mini's taps index its **visits** (48 = 2 x 24, the last the final norm).
3. The boot's loader check took the **DSpark** drafter's bytes off a DFlash2 boot's target weights, which the plan never priced
   (a 346 MB hole: `the loader holds 14552899328 bytes of weights, the plan priced 14206530240`).
4. The DFlash2 round's **head cost table was 0 ms**, which `CostModel` refuses: `bad draft cost: draft head: step time 0 ms at 1 rows`.

With those in, a boot of `--spec dflash2 --draft …/Inkling-2-Mini-DFlash2` at `DRAFT_QUANT=8` serves and passes the reply gates:
**PASS pin** and **PASS spec** (drafted == serial, concurrent == solo), `decode_acceptance 0.5077`, 3.2405 tokens a round, mean4
**89.73 tok/s** (prose 64.88 / code 121.09 / json 88.60 / structured 84.38), c4 125.50, c8 140.52. Against the DSpark drafter's
recorded mean4 **91.438** that is **-1.7 tok/s**: the 8-bit draft's acceptance (0.508) does not pay for its proposal (4.35 ms against
DFlash2's 5.96 and DSpark's 3.25), which is the argument for the 4-bit form *once its kernel is fixed* (below).

## 1. The isolated check first: the kernel is right

`draft_quantised_linear_matches_bf16` (never run before) — one projection (`layers.0.mlp.gate_proj`, `[6912, 2304]`), packed both
ways from the same weights, bf16 linear against `Fp8Weights`/`Mxfp4Weights` + `f16_to_bf16`:

| precision | rows | cos | rel RMS |
|---|---:|---:|---:|
| E4M3 + E8M0 per 32x32 tile | 8 | 0.999644 | 2.67e-2 |
| E4M3 + E8M0 per 32x32 tile | 128 | 0.999644 | 2.67e-2 |
| E2M1 + E8M0 per row and 32 | 8 | 0.992964 | 1.18e-1 |
| E2M1 + E8M0 per row and 32 | 128 | 0.992997 | 1.18e-1 |

`raw/quantcheck-{8,4}.txt`. The check's row count is now a knob (`DFLASH2_ROWS`) so the context absorb's 128-row chunk is covered as
well as the proposal's 8: **the kernel, the pack and the scale layout are correct at both shapes** (`pack_bf16` writes
`scale[n/32][k/32]`, which is what the kernel indexes). That ruled out the pbc record's first suspicion.

## 2. The whole wiring in one process, and the bisect to the load

`dflash2_mini_acceptance` (the instrument the pbc lane built) over 9 real-id prompts of 320 tokens, context 256, 64 generated a
prompt, 513 blocks. As stored it reproduces the record's bf16 figure (0.7310 at position 1, 5,977 us a proposal); at `DFLASH2_QUANT=8`
it reproduced the defect exactly: **0.0000, 513 of 513** (`raw/wire-q8-broken.txt`).

Then a lab knob, `DFLASH2_QUANT_ONLY=<substr>[,<substr>]` (quantise only the projections whose name matches — serving sets nothing),
showed that **any single quantised projection breaks the proposals**, so it was not one tensor: `fc` alone 0.0507 at position 1,
`gate_proj` alone 0.144, all-but-none (every projection left as stored) 0.7310. A probe of the projection's input and output
(`REXL3_DRAFT_DEBUG`, since removed) showed the input non-zero (`rms 3.96`) and **every quantised projection's output identically
zero**.

The cause: `LoadCtx::raw16` in the pipelined load mode copies the tensor into a host-mapped buffer **on a loader thread**, and
`DevBuf::download` reads that buffer directly with no wait — `w.to_vec::<u16>()` right after the upload returned the buffer as
allocated, i.e. zeros. `pack_bf16`/`pack_f32` then quantised zeros. The isolated check passed because it reads `Pack::bf16`, the
pack's own host bytes — a different source from the load path's, which is exactly why a check and a serving run disagreed.

**The fix** (`crates/model/src/draft.rs`): the quantised forms are packed from `pack.bf16("name.weight", [n, k])` — the same `[n, k]`
BF16 the entry asserts — and the device copy is only uploaded for the as-stored path. `raw/negative-*` does not apply: there is no
eline beyond the one branch.

## 3. Acceptance and cost, one process, the same 513 blocks

| precision | p1 | p2 | p3 | p4 | p5 | p6 | p7 | delta at p1 | proposal | device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| as stored (bf16) | 0.7310 | 0.6613 | 0.6855 | 0.7059 | 0.7167 | 0.7442 | 0.7656 | — | 5,977 us | 994.1 MiB |
| E4M3 + E8M0 32x32 (8) | **0.7251** | 0.6694 | 0.6867 | 0.7076 | 0.7107 | 0.7326 | 0.7619 | **-0.0059** | **4,347 us** | 633.8 MiB |
| E2M1 + E8M0 row x32 (4) | **0.7076** | 0.6501 | 0.6610 | 0.7372 | 0.7391 | 0.7176 | 0.7869 | **-0.0234** | 34,510 us | 475.7 MiB |

`raw/wire-q{0,8,4}.txt`. Both precisions are inside the 0.03 the item sets; before the fix both were 0.0000.

**The 8-bit proposal: 4,347 us, -1,630 us of the as-stored 5,977.** That is exactly the draft's weight bytes halved
(784.1 MB -> 392 MB at 240 GB/s = 1,633 us), and the profile says the draft's own kernels are at their floor: `fp8_gemm_sk_kernel`
46 launches a proposal at 42.4 us, 200 GB/s of the packed weights, **84% of the byte floor** (`raw/prof-q8.txt`). The remaining
2.4 ms of the proposal is not the draft's weights and does not move with `DRAFT_QUANT`: the target's unembed (6-bit EXL3 over
201,024+ columns) read once a proposal, the selector's two `[201024, 256]` codebooks (206 MB), and the draft's attention. So the
item's "<= 2.2 ms for 8 bits (392 MB at 240 GB/s)" is the *draft weights'* floor, reached (1.95 ms measured for them); a proposal
under 2.2 ms needs the head or the codebooks in a narrower form — a separate item.

**The 4-bit proposal is 34,510 us and that is a kernel defect, not this contract.** `fp4_gemm_kernel` (decode shape, grid
`(n/32, 1)`) takes 715 us a launch for 1.2-8 MB of nibbles — 11 GB/s, one twenty-eighth of the byte floor — where the fp8 kernel at
the same shapes takes 42 us (`raw/prof-q4.txt`). Its acceptance is no longer the blocker (0.7076); its cost makes it 5.8x the
as-stored draft, so 4-bit is loadable and correct tonight and **not competitive until that kernel is rewritten** (the per-32-input
scale means the dot chain is 32 fma per k tile with two `__syncthreads` a tile, and the tile is one warp's column — a tensor-core
version, or the `fp4_gemm_kernel<32>` row tile at 8 rows, is the next experiment; not attempted here).

## 4. The round, at the window table the item prints

`round(d) = window(d) + proposal`, window(d) = 18.4 / 22.3 / 25.2 / 28.9 / 31.6 / 34.1 / 38.5 ms for d = 1..7, proposal as measured;
the harness's own window measurement and tokens a round come from the same run (`DFLASH2_DEPTH`, `raw/wire-q*.txt`).

| d | as stored | 8-bit | 4-bit |
|---:|---:|---:|---:|
| 1 | 24.38 | 22.75 | 52.91 |
| 2 | 28.28 | 26.65 | 56.81 |
| 4 | 34.88 | 33.25 | 63.41 |
| 7 | 44.48 | 42.85 | 73.01 |

The as-stored table is this lane's control (proposal 5.977 ms against the wiring commit's 5.958). At eight rows the harness measures
78.6 tok/s as stored, **78.2 at 8 bits** (42.29 ms a round) and 43.8 at 4 bits: the 8-bit draft buys 1.6 ms of proposal that the
round's 8-row verify hides (41.90 -> 42.29 ms measured, inside the round's own noise), and 4-bit loses 34 ms.

## 5. Replies unchanged

On a boot of `5be42fb5` with `--spec dflash2 --draft …/Inkling-2-Mini-DFlash2 DRAFT_QUANT=8` (the quantised draft *in the loop*):
**`PASS pin`** — every pinned reply, generated ids and all, is the one the engines before this one gave — and **`PASS spec`**
(drafted == serial, concurrent == solo), `raw/decode-dflash2-q8.txt`, `raw/spec-dflash2-q8.txt`. The drafter proposes and the target
verifies, so the quantisation can move a proposal and not a reply; the gates say so on the real server.

`bench spec` and `bench decode` also pass on the shipping `SPEC=dspark` path, which the four fixes leave alone: the as-stored and EXL3
branches of `load_linear` are untouched, and the plan's subtraction is unchanged for DSpark (`dspark_wanted` is true there, so
`drafter_planned` is the same figure it always was).

## 6. What is still open

* **The fp4 decode kernel** (§3): 4-bit is correct and 5.8x the as-stored proposal cost. `fp4_gemm_kernel`'s decode shape (grid
  `(n/32, 1)`, one warp a column, two `__syncthreads` a 32-wide k tile) runs at 11 GB/s of its own nibbles. The next experiment is
  the tensor-core shape or the `<32>` row tile at 8 rows; neither was attempted.
* **The proposal outside the draft's weights** (§3): the target's unembed and the selector's codebooks are 2.4 ms of the 4.35 and do
  not move with `DRAFT_QUANT`.
* `cargo test -p gb-model --lib` does not compile at this tree for a reason unrelated to this item (`families/glm/ops.rs:449`,
  `for &l in &taps` over a `&&[usize]`); the integration tests this item needs build and pass.

## State

Server stopped after the gates (`stop: SIGTERM`, `gpu: nothing of ours`); GPU idle under the unchanged 2,200 MHz cap; node 1
untouched; engine worktree `dq8` clean at `5be42fb5` (four commits on `db812088`: the load fix, the tap units, the plan subtraction,
the head cost). The draft's pack (`incoai/Inkling-2-Mini-DFlash2`, revision `4f9088ea…`) is on node-2 at
`models/Inkling-2-Mini-DFlash2` (990 MB), with a 9-prompt real-id corpus at `lab/rexl3-inkling2-loop-dq8/prompts`.
