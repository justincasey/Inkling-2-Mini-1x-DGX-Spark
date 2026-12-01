# dflash2-cache: the trained DFlash2 draft and the prefix cache in one boot

Engine `5cf49a847070` (lab build of `967926dd` + `5cf49a84`), binary sha256
`384cee452ccc3c030d8ec8c2587105b31e90fac9265f3614809f311b8157ee98`, node-2 (node-2), GPU capped at 2,200 MHz,
TP1, greedy. Booting config: `SPEC=auto DRAFT_PICK=auto DRAFT_QUANT=8 PREFIX_CACHE=on` (the pack's own DSpark drafter and the
trained DFlash2 draft both attached, chosen per stream; the draft at E4M3). Raw evidence: `raw/`.

## Verdict

**One boot carries both the trained DFlash2 draft and the prefix cache, and every cached reply is byte-identical.** A snapshot now
stores the draft's context window (the 2,048 positions before the cut, K and V of its five layers) beside the target's rings and
conv state; a restore puts the window back and sets the slot's draft context to the snapshot's length. No snapshot is taken while an
attached drafter is not at the snapshot's length, so the rank never restores a stale ring.

## Gates

- **`PASS cache`** — `bench cache`: short/medium/long/xlong/70k prompts (2,043 / 8,347 / 73,167 tokens for the sizes that matter)
  and two shared-prefix pairs; every cached reply equals its uncached reference, every uncached/cold reply reports 0 cached tokens,
  and every warm/shared reply is a hit (`raw/cache-gate.json`).
- **`PASS spec`** on the cache-on boot (`raw/spec-gate-cache-on.json`) and on the cache-off boot (`raw/spec-gate-cache-off.json`):
  9 gate replies each, every drafted reply equal to its serial reference (drafted all: 1,392 drafted / 743 accepted, 0.5338,
  2.88 tokens a round on; 1,285 / 698, 0.5432, 2.5888 off).
- **Identity (fallback, stated)**: the 73-prompt external harness (`external-harness-v1`, prompt-set sha
  `07dc37be5a53d2681d462412fc5f94c69540e7c20233eee84df8f6b7118b73e2`) and its prompt set are not on this machine, so the
  claiming run's 73 shas could not be replayed. Instead: the spec gate's 9 replies are **identical** cache-on vs cache-off (all five
  prompts' serial and drafted arms plus the four concurrent replies), and a **20-prompt sample** (`raw/probe20-*.json`: prose, code,
  structured, multilingual, and four 8.3K–9.1K-token document prompts; greedy, draft on, cache off, 64 tokens each) is identical
  cache-on vs cache-off, id for id.
- **Warm-prefix acceptance is not degraded** (cold vs warm reply of the same prompt, `raw/cache-gate.json`):

| prompt | tokens | warm cached tokens | cold drafted/accepted/rounds/tpr | warm drafted/accepted/rounds/tpr |
|---|---:|---:|---|---|
| long | 2,043 | 1,979 | 146 / 85 / 42 / 3.0476 (0.5822) | 144 / 85 / 42 / 3.0476 (0.5903) |
| xlong | 8,347 | 8,283 | 114 / 108 / 19 / 6.7368 (0.9474) | identical |
| 70k | 73,167 | 73,103 | 127 / 104 / 23 / 5.5652 (0.8189) | identical |

- **Decode rate unchanged** (`bench decode`, cache-on vs cache-off): c=1 95.387 vs 94.653 tok/s; prose 64.779 vs 64.258; code
  129.069 vs 128.300; json 101.139 vs 99.921; structured 86.560 vs 86.134; c=4 124.511 vs 122.504; c=8 136.776 vs 137.548.
  The ~65 tok/s prose probe keeps its rate while the cache adds its prefill savings.
- **Warm TTFT** (`raw/cache-ttft.json`): 2.4K prompt cold 0.9627 s, warm **0.1335 s** (7.2x; first cached 1.0549 s); 73K prompt
  cold 35.123 s, warm **0.2229 s** (157.6x; first cached 35.279 s). Cache counters over the run: 26 lookups, 14 hits, 460,140
  tokens saved, 10 inserts, 0 evictions.

## Footprint

One snapshot slot grows from 170,835,968 B to 221,237,760 B when both drafters are attached:
170,835,968 (rings + conv) + 8,458,752 (pack drafter's rings and `f_rnn`) + 41,943,040 (DFlash2 window, 5 layers x 2 x
2,048 x 8 x 128 x 2 B) = **+48.07 MiB a snapshot** (+806.4 MB at the plan's 16 entries). The plan priced it from boot: the
capacity line reads `prefix_entries=16 prefix_gib=10.10` with `drafter=dflash2`, and `enable_snapshots` compared the allocation
with the plan to the byte (no boot warning).

## Soundness test

`a_dflash2_snapshot_restores_the_context_window` on the real pack and draft (`inkling2_loop_spec`, GPU): a 3,000-token prefill's
snapshot, whose window wraps the draft's 2,560-row ring, restores bit for bit into another slot
(`Draft::ring_window_hash` equal, `LOOP_SPEC_dflash2_snapshot_bytes 212779008 priced 212779008`); the restored slot's proposals
equal the original's and are non-empty, and both absorb the next commit to the same length.

## Boot log

`raw/serve-cache-on.log`: `event=inkling2_loop_dflash_attached ... form=e4m3`, `event=inkling2_loop_drafter_loaded ... (dspark)`,
`event=prefix_cache_plan entries=16 pages=1536 gib=10.10`, ready in 16 s. No `snapshot_skipped`, `snapshot_failed` or
`restore_no_draft_state` events in either boot.
