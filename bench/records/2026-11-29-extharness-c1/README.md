# extharness-c1: this stack on the external 73-prompt harness (gate `extharness-c1`)

First measurement of the Inkling-2-Mini REXL3 stack on the benchmark author's public extharness (0.3.0), the harness behind the public
leaderboard, so the numbers are directly comparable with it.

- Node `node-1`, engine `9f4fcbea` (lab build: glue gain+forget and MoE 64-column tiles; pin `59d08a9c`), pack
  `44c78c9d`, profile `bootstrap`, `SPEC=dspark`, `PREFIX_CACHE=on`, `VISION=on`, prefill chunk 4,096, GPU capped at 2,200 MHz.
- Harness: `extharness run --mode full --effort low --effort-field template --max-tokens 256 --temperature 0 --metrics`,
  client on the node over loopback, the shipped `extharness-v1` prompt set (73 prompts), `--prime` on. The engine honours
  `chat_template_kwargs.reasoning_effort` exactly like the top-level field (checked: low 330 vs high 441 completion tokens).
- Raw: `raw/base.json` (the harness result file).

| category | n | geomean tok/s | tok/step | client step ms |
|---|---:|---:|---:|---:|
| agentic | 12 | 79.7 | 3.32 | 41.7 |
| code | 14 | 81.9 | 2.67 | 32.5 |
| longctx | 9 | 78.1 | 2.67 | 34.2 |
| multilingual | 8 | 56.1 | 1.29 | 23.1 |
| prose | 18 | 59.3 | 1.58 | 26.6 |
| structured | 12 | 75.7 | 2.45 | 32.4 |
| **ALL** | **73** | **70.9** | **2.21** | **31.2** |

Against the published lossless rows on the same harness: the benchmark author 73.7 ALL / 65.8 prose / 39.9 ms step / 2.94 tok/step;
Frankengine exact 76.8 ALL / 67.5 prose. **Our step is the fastest of the three and our tokens per step the lowest**: the gap is
draft acceptance (prose 1.58 tok/step against the benchmark author's 2.43), not kernel speed. At our 31.2 ms step, 2.94 tok/step would read
94 tok/s, and a 2 ms cheaper step alone reads 75.7. That is the target's arithmetic.
