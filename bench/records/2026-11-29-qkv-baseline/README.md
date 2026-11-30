# qkv-baseline: the per-kernel decode step of engine `59d08a9c` (gate `speed-kernel-baseline`)

Engine `59d08a9c5e9f9d3ce96ed9d2353c68b70169cc1a` (the pin of `config/pins.sh`), node-1, GPU capped at 2,200 MHz
(`nvidia-smi -lgc 2200,2200`, applied by every start and never released), TP1, bootstrap profile, shipping defaults
`SPEC=dspark PREFIX_CACHE=on VISION=on`, greedy, `DROP_CACHES_EVERY_S=0`. Raw outputs under `raw/`.

This is the A/B floor for a later kernel change: every number below is a `nsys` kernel statistic or a `bench decode`
metric, none is an estimate.

## Configuration and provenance

- Serve line: `raw/serve-command.txt` (what `./inkling2mini.sh print-serve` prints; `start` runs exactly it).
- Engine: `rexl3-serve --version` → version 0.1.1, commit `59d08a9c…`, fingerprint `fp_59d08a9c5e9f_f2c81e67_cb1311`,
  nvcc 13.0.88, `cuda_arch sm_121`, kernel hash `f2c81e67b7de2016`; binary sha256 `a5fc40a7…` (all in `meta.json`).
- Pack: `vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw@44c78c9d`, 13 files, served from
  `/home/spark/models/Inkling-2-Mini-SAGE-REXL3-4.23bpw`; `doctor` green before the run.
- GPU: GB10, driver 580.178.04, `Graphics`/`SM` 2190 MHz at rest under the 2,200 MHz cap.
- `DROP_CACHES_EVERY_S=0`: the node's sudoers grants `NOPASSWD` only for `/usr/bin/true` and
  `nvidia-smi -lgc 2200,2200`, so the guard's page-cache drop (`sudo -n sh -c 'sync; echo 1 > /proc/sys/vm/drop_caches'`)
  needs a password and fails. The guard itself still armed and enforced its floors on every start
  (`GuardStart 2048 MiB`, `Guard 1024 MiB`); only the optional drop was off. This is the one deviation from the recipe's
  defaults and it is a node-permission fact, not a measurement choice.

## What was measured

1. `./inkling2mini.sh bench decode`, one run after its discarded `warm` phase: `raw/bench-decode/` (`bench-decode.out`,
   `bench-decode.json`, `metrics.txt`, `gates.txt`). c = 1, 512 tokens a kind:
   prose 52.742, code 130.859, structured 89.663, json 99.292 tok/s; mean of the four **93.139 tok/s**; c = 4 117.14,
   c = 8 140.47; acceptance 0.549, 2.4586 tokens/round; `PASS pin` (the replies equal `bench/reference.json`).
2. `nsys profile -t cuda,nvtx --cuda-graph-trace=node` of the server (`SERVE_WRAP`), one 128-token request each:
   - `logs/nsys-qkv-prose3k8.nsys-rep` (sha256 `29a69f5c…`): **3,687 prompt tokens**, 128 generated, 121 rounds,
     18 drafted / 6 accepted → serial windows. This is the 1-row table.
   - `logs/nsys-qkv-3k8.nsys-rep` (sha256 `2377067b…`): 3,827 prompt tokens, 128 generated, 39 rounds, 115 drafted / 88
     accepted → 3-to-8-row windows. This is the drafted table.
   - `logs/nsys-qkv-prose.nsys-rep`: 2,353 prompt tokens, 125 rounds; a rehearsal, not quoted.
   The reports stay on the node (36 MB each exported); `raw/` holds the exported tables, not the binaries.
3. Export: `nsys export --type sqlite` of each report, then

```
python3 tools/kernel_rounds.py nsys-qkv-prose3k8.sqlite --one-rows   # raw/nsys-kernel-table-1row.txt
python3 tools/kernel_rounds.py nsys-qkv-3k8.sqlite                   # raw/nsys-kernel-table-8row.txt
python3 ../2026-11-23-round-baseline/tools/nsys_rounds.py nsys-qkv-prose3k8.sqlite 40   # raw/nsys-round-table.txt
```

`tools/kernel_rounds.py` treats a decode step as one window graph launch on the engine thread; a round is the interval
between two window launches. It keeps the windows of one row (span < 21 ms: the rows ladder of `docs/DECODE-SPEED.md`
puts 1 row at 19.1 ms and 2 rows at 22.5 ms) and prints, per kernel (short name, `gridX`), launches per window, the
median duration of a launch and the summed duration of a window. `nsys_rounds.py` is the round parser of the
2026-11-23 record, unchanged.

## The step at one row (3,687 positions, 128 generated, median of 106 serial windows)

| quantity | us | source |
|---|---:|---|
| window span (the step) | **19,410.5** | `raw/nsys-kernel-table-1row.txt` (min 19,236.8, max 20,976.4) |
| round period, window launch → next window launch | **20,980.5** (n = 105) | same |
| serial round period (next launch a window, no proposal between) | 20,986.9 (n = 104) | same |
| sum of all window kernels over all streams | 37,705.4 | same |

The graph has 2,887 nodes a window (kernels, copies and memsets; 2,883 kernels) at every row count; the rows show in
the duration, not the node count. Profiler overhead: `docs/DECODE-SPEED.md` brackets `nsys` at about +10 %; the
2026-11-23 step at 3,800 positions was 19,146 us and this one is 19,410.5 us, +1.4 %.

## Per kernel at one row

Launches a window, median and sum of a window, on the window graph (side lanes overlap, so the sum, 37.7 ms, exceeds
the 19.4 ms span). `raw/nsys-kernel-table-1row.txt` is the full list.

| kernel (gridX) | what | launches/window | median us | sum us/window | GB/s |
|---|---|---:|---:|---:|---:|
| `linear_kernel` 8 (`wk`, `wv`) | dense EXL3, 1.77 MB a launch | 96 | **18.43** | 1,822.4 | **96** (derived) |
| `linear_kernel` 3 (`wr`) | 0.66 MB a launch | 48 | **11.55** | 581.6 | **57** (derived) |
| `linear_kernel` 24 (`wq`, `gate`) | 5.31 MB a launch | 96 | 25.63 | 2,566.5 | |
| `linear_kernel` 18 (`wo`) | 5.31 MB a launch | 48 | 25.66 | 1,247.0 | |
| `linear_kernel` 1571 (unembed) | 347.5 MB | 1 | 1,483.04 | 1,488.5 | |
| `rot_in_kernel` 1 / 8 | Hadamard rotations | 289 + 126 | 1.54 / 2.56 | 1,038.7 | |
| `rot_out_kernel` 1 | Hadamard rotations | 288 | 2.50 | 1,009.6 | |
| `moe_gemv_kernel` 9 (gate/up) | routed experts | 126 | **61.70** | 7,335.8 | route-dependent |
| `moe_gemv_kernel` 18 (down) | routed experts | 126 | **47.81** | 5,343.7 | route-dependent |
| `attn_kernel` 1 | attention (sliding 40, global 8) | 48 | **28.38** | 1,626.8 | |
| `merge_kernel` 1 | attention merge | 48 | 28.19 | 1,358.9 | |
| `down_combine_kernel` 1 | MoE tail | 126 | 30.48 | 3,601.4 | |
| `gateup_epilogue_kernel` 8 | MoE tail | 126 | 18.99 | 2,413.2 | |
| `lin_narrow_kernel` 288 / 8 | dense narrow (new in this engine) | 192 + 96 | 4.00 / 8.29 | 971.2 + 764.9 | |
| `select_kernel`, `mix_kernel`, `mix_raw_kernel`, `conv_kernel`, `pair_kernel`, `blend_kernel` | glue and loop controllers | 48-96 | 2.78-11.55 | 2,354.3 together | |

Achieved GB/s uses the documented launch sizes (1.77 MB for `wk`/`wv`, 0.66 MB for `wr`, from `docs/DECODE-SPEED.md`):
bytes ÷ median. The durations include the PDL wait of each launch for its predecessor, as in the 2026-11-23 record.

## Compared with the 2026-11-23 numbers (`docs/DECODE-SPEED.md` lines 82-105, engine `1d53344`, 3,800 positions)

| figure | 2026-11-23 | this record (59d08a9c) |
|---|---:|---:|
| step (window span) at 1 row | 19.146 ms | 19.4105 ms (+1.4 %) |
| `linear_kernel` 8x4 (`wk`/`wv`) median | 18.7 us | 18.43 us |
| achieved `wk`/`wv` | 95 GB/s | 96 GB/s |
| `linear_kernel` 3x4 (`wr`) median | 12.0 us | 11.55 us |
| achieved `wr` | 55 GB/s | 57 GB/s |
| `linear_kernel` 24x4 / 18x4 median | 25.5 / 25.7 us | 25.63 / 25.66 us |
| unembed 1571 blocks | 1,484 us | 1,483.04 us |
| `rot_in` + `rot_out` summed a step | 1,590 us | **2,048.3 us** (`rot_in` 1,038.7 + `rot_out` 1,009.6) |
| `moe_gemv` gate/up and down medians | 43-66 us | 61.70 and 47.81 us |
| `moe_gemv` summed a step | 11,700 us | 12,679.5 us |
| attention | visit 34-38 us sliding, 61 us global; `attn_kernel` + `merge_kernel` + prologue + bias + `ring_write` 3,754 us (3,710.3 here) | `attn_kernel` 28.38 us median / 1,626.8 us summed; `merge_kernel` 28.19 / 1,358.9 |
| c = 1 mean of the four kinds (`bench decode`) | 81.632 tok/s | 93.139 tok/s |

Two differences are the engine, not noise: this build carries `lin_narrow_kernel` (288/8/16/3/4) that the 1d53344
timeline does not, and it makes more rotation launches (`rot_in` 415 + `rot_out` 288 a window). `docs/DECODE-SPEED.md`'s
"visit 388 us" and the 19.146 ms step are a timeline span of one core visit and a graph replay, while the per-kernel
table here sums all streams of a window: only the window span and the per-launch medians are directly comparable.

## What is measured and what is derived

- Measured: every microsecond (`nsys` kernel `start`/`end`), every launch count, the window span, the round period, and
  the `bench decode` tok/s (wall clock of the phase).
- Derived: the GB/s columns (`bytes ÷ median`, with the weight sizes documented, not re-read from the pack) and the
  "1 row" attribution of a window (span < 21 ms, the ladder of `docs/DECODE-SPEED.md`); the node count 2,887 includes
  copies and memsets (2,883 kernels), which is why the parser and the kernel table differ by four.

## State after the run

`./inkling2mini.sh stop`: server stopped, guard gone, GPU holds nothing of ours; the 2,200 MHz cap remains applied
(`Graphics` 2190 MHz at rest). Nothing was run on any other node.
