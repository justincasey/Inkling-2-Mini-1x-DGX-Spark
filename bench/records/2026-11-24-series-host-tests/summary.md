<!-- host-table:start -->
| command (`REXL3_NO_CUDA=1`, `--locked`) | result |
|---|---|
| `cargo test -p gb-model --lib inkling2` | 146 passed, 0 failed (1 of the passes returned early) (`families::inkling2::`: 31 passed, 0 failed; `families::inkling2_loop::`: 115 passed, 0 failed (1 of the passes returned early)) |
| `cargo check -p gb-model -p gb-cuda --lib` | exit 0 |
| `cargo test -p gb-cuda --test inkling2_attn` | 0 passed, 0 failed |
| `cargo test -p gb-cuda --test inkling2_attn_oracle` | 1 passed, 2 failed (1 of the passes returned early): **FAILED** `small::cpu_reference_matches_the_python_oracle`, `mini::cpu_reference_matches_the_python_oracle` |
| `cargo test -p gb-cuda --test inkling2_dense_pipe` | 0 passed, 0 failed |
| `cargo test -p gb-cuda --test inkling2_dspark` | 0 passed, 0 failed |
| `cargo test -p gb-cuda --test inkling2_loop_vision` | 0 passed, 0 failed |
| `cargo test -p gb-cuda --test inkling2_moe` | 0 passed, 0 failed |
| `cargo test -p gb-cuda --test inkling2_moe_mixed` | 0 passed, 0 failed |
| `cargo test -p gb-cuda --test inkling2_ops` | 0 passed, 0 failed |
| `cargo test -p gb-cuda --test nccl_oneshot_quad` | 1 passed, 0 failed (1 of the passes returned early) |
| `cargo test -p gb-cuda --test pdl_order` | 0 passed, 0 failed |
| `cargo test -p gb-cuda --test roce_latency_pair` | 1 passed, 0 failed (1 of the passes returned early) |
| `cargo test -p gb-engine --test chained_round` | 2 passed, 0 failed |
| `cargo test -p gb-engine --test class_prior` | 1 passed, 0 failed |
| `cargo test -p gb-engine --test copy_hybrid` | 6 passed, 0 failed |
| `cargo test -p gb-model --test inkling2_loop_graphs` | 9 passed, 0 failed (8 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_loop_prefill_perf` | 1 passed, 0 failed (1 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_loop_prefix` | 7 passed, 0 failed (7 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_loop_rank` | 2 passed, 0 failed (2 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_loop_routelog` | 6 passed, 0 failed (1 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_loop_spec` | 9 passed, 0 failed (9 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_loop_spec_timing` | 1 passed, 0 failed (1 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_loop_stall` | 1 passed, 0 failed (1 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_loop_vision` | 2 passed, 0 failed (2 of the passes returned early) |
| `cargo test -p gb-model --test inkling2_vision` | 3 passed, 0 failed, 1 ignored (3 of the passes returned early) |
| `cargo test -p gb-server --test inkling2_format` | 18 passed, 0 failed |
| `cargo test -p gb-server --test inkling2_loop_chat` | 19 passed, 0 failed |
| `cargo test -p gb-server --test stop_in_batch` | 6 passed, 0 failed |
| `cargo test -p gb-vision --test inkling2_loop_preprocess` | 3 passed, 0 failed |
| `cargo test -p gb-vision --test inkling2_preprocess` | 2 passed, 0 failed |
<!-- host-table:end -->

<!-- probe-table:start -->
| scripted reply, token ids | requests | overflowed (HTTP 503) |
|--:|--:|--:|
| 24 | 400 | 0 |
| 44 | 400 | 0 |
| 60 | 400 | 0 |
| 64 | 400 | 18 |
| 65 | 400 | 15 |
| 72 (this test's own reply) | 400 | 22 |
| 74 | 400 | 34 |
| 104 | 400 | 77 |
| 304 (generates 256: capped by max_tokens) | 400 | 206 |
| 1004 (generates 256: capped by max_tokens) | 400 | 210 |
<!-- probe-table:end -->

<!-- shared-lib-table:start -->
| crate, lib tests (the whole suite) | passed | failed | ignored | of the passes, returned early |
|---|--:|--:|--:|--:|
| `gb-sched` | 98 | 0 | 0 | 0 |
| `gb-spec` | 77 | 0 | 0 | 0 |
| `gb-vision` | 114 | 0 | 0 | 0 |
| `gb-engine` | 2 | 0 | 0 | 0 |
| `gb-server` | 116 | 0 | 0 | 0 |
| `gb-cuda` | 171 | 0 | 3 | 23 |
| `gb-model` | 1,531 | 8 | 17 | 106 |
| `gb-model` on the base `02ef8cba` | 1,383 | 8 | 17 | not counted |
<!-- shared-lib-table:end -->
