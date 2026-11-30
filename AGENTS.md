# Agent Instructions — Inkling-2-Mini-1x-DGX-Spark

This is a serving-recipe repository. A change is correct only when the pinned stack serves and a record says so.

## Read first

- `README.md` — lane, pack, pins, risks.
- `docs/FIT.md` — per-rank weights and KV math.
- `intake/intake.json` — manifest/census/footprint evidence.
- `docs/DECISIONS.md` — decisions and traps.

## Rules

- Pins in `config/pins.sh`; not tunable from `.env`.
- No invented numbers: a quoted number needs `bench/records/<date>/meta.json`.
- Fail closed: no flag that skips a gate; the memory guard is mandatory.
- The GPU SM clock cap (2,200 MHz, `GPU_CLOCK_CAP_MHZ` in `config/pins.sh`) is hardware protection: in place whenever any work runs on any node,
  never released, raised or changed; no reset, no A/B across clocks. Every tool that runs GPU work applies it first (`scripts/gpu_cap.sh`).
- Remote scripts receive variables by name (no `$1`).
- Merged serve config, never a quant block mounted over `config.json`.
- Run the static tests before any hardware run.

## Before finishing

```bash
bash tests/test_recipe.sh                            # static tests; the last line is `test_recipe: N passed, 0 failed`
python3 tests/test_records.py                        # the record checker every node rung relies on
python3 tests/test_bench.py && python3 tests/test_gates.py     # the bench tools and the gate rules
python3 tests/test_loop_oracle.py && python3 tests/test_c4_model.py   # the loop oracle; the c=4 decode model
python3 -m py_compile bench/*.py scripts/*.py tests/*.py
python3 scripts/roofline.py | grep -F '**14.000**'   # resident total equals the card's 14.00 GiB
python3 scripts/check_spec.py                        # the port spec's source table and unknowns (the ladder's `spec` rung); the last line is `check_spec: PASS ...`
```

List only commands that exist in the tree: each of these runs from a fresh clone.
