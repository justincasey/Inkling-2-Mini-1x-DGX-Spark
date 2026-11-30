# RECON 2026-11-29 — the A-lane deployment's latency (notes only, no changes made)

Server: node-1, `http://node-1:8000`, engine `967926d` (the fixture-free export of the v0.1.3 merge), installed by the recipe's
launcher (2,200 MHz cap, memory guard), started with the claimed decode configuration:

```
SPEC=auto DRAFT_PICK=auto DRAFT_QUANT=8 PREFIX_CACHE=off  (EXTRA_ENV: REXL3_INKLING2_LOOP_SPEC_COPY=off)
```

The report under investigation: **p95 5.4 s, "barely used any KV", "incredibly slow and unresponsive"**. Everything below is read
from the running server and from probes against it; nothing was changed and no record was written from a modified state.

## What the server says

| fact | value |
|---|---|
| requests admitted (at recon time) | 193, queue depth 0, 0 rejected, 0 queue timeouts, 1 cancelled total |
| GPU | 96 % busy while the client was generating; **0 % idle**; 2,170 MHz (under the 2,200 cap), 63.7 W, 67 °C |
| host | load 0.49, one `rexl3-serve` process at 16.8 % CPU; a `/metrics` scraper polls once a second (0.2-0.4 ms each) |
| spec counters (all traffic) | 27,392 drafted, 12,201 accepted, 9,524 rounds → **1.28 accepted a round, 2.28 tokens a round** |
| per-stream picks | **61 DFlash / 62 DSpark** — a coin flip on this traffic |
| prompt sizes seen | p50 **209** tokens, p95 **2,695**, max **15,726** |
| first-token (server `headers_ms`) | median a few ms; tail 0.65 s, 1.5 s, 8.2/8.6/8.8 s, 36.9/38.4 s (the last pair from the 8,335-token long-context requests of the claim run) |

## Probes (the client's request shape, measured)

A normal chat prompt, `max_tokens=512`, non-streaming, against the idle server:

| request | wall | tokens | of which reasoning | tok/s |
|---|---:|---:|---:|---:|
| effort low | **3.71 s** | 244 | 116 | 65.8 (≈73.7 decode-only after ~0.4 s first token) |
| effort low (repeat) | 3.72 s | 244 | 116 | 65.6 |
| default effort | 4.68 s | 306 | 187 | 65.4 |
| effort none | 4.46 s | 274 | 114 | 61.4 |

Under the client's concurrent load (GPU 96 %) the same request read 3.74 s; idle it reads 3.71 s — the load costs little because a
single stream is memory-latency bound, but a second stream shares the bandwidth.

## Findings, ranked

1. **The latency is the reply length, not the engine.** 244-306 generated tokens cost 3.7-4.7 s at 65-66 tok/s wall (≈74 tok/s
   decode-only). A p95 of 5.4 s is a reply of ~330-350 tokens. The engine's own defaults are `default_thinking=off default_effort=-`,
   **but the model still emits reasoning tokens** — 116 of 244 at `reasoning_effort=low`, 114 at `none`, 187 at default. The
   template's `reasoning_capabilities` declare the control (`levels=none,minimal,low,medium,high,xhigh,max`, `switch=-`), so a
   client that does not set an effort pays the model's own default thinking.
2. **Decode speed is at spec.** 73-74 tok/s decode-only against the 75.5 ALL the config measured on the 73-prompt harness (that
   number is a stream measure over 256-token replies at effort low; the wall-clock figure here includes the first token).
3. **The per-stream pick is a coin flip on this traffic (61/62).** The claimed config's prose advantage comes from the trained
   DFlash drafter; the pack's DSpark is the slower one on prose (58.4 against 70.9 in the claim). Half the rounds here run DSpark.
4. **Large prompts pay full prefill every time.** `PREFIX_CACHE=off` is part of the claimed configuration; a p95 prompt of 2,695
   tokens costs ~1.1-1.4 s of prefill on every request (at 2.35K tok/s), and the 15.7K maximum costs ~6 s.
5. **Non-streaming clients see the whole wait.** The reply, reasoning included, only lands at the end; a streaming client shows text
   from the first token (~0.3-0.5 s) and the same total token rate.
6. **No fault in the queue, memory or clocks:** queue 0, 0 rejections/timeouts, GPU 0 % idle and 96 % under load, clocks under the
   cap, KV at p50 209 tokens per request (the "barely used any KV" observation is the prompt size, not a pool problem).

## Ranked next checks (not run — recon only)

1. The client's actual request shape: streaming or not, `reasoning_effort`, `max_tokens`, and whether it sends several requests per
   turn. That alone explains the 5.4 s p95 if replies run to 300+ tokens non-streamed.
2. Per-request completion and reasoning tokens in the server log (today only first-token time is logged), so a p95 can be split into
   "tokens" and "rate".
3. A copy-on versus copy-off A/B on this node for the client's traffic: the deployed config has `SPEC_COPY=off`, and the merge note
   measured the copy hybrid at +1.8 % mean4.
4. Whether the client's prompts pick DSpark; if they do, the claimed config's prose advantage is not reaching that traffic (the pick
   is a coin flip here, 61/62).
5. A prefix-cache-on boot if the client repeats long prompts: 2.7K tokens of prefill per request is ~1.2 s of the 5.4 s p95.

No configuration was changed, no record was taken from a modified state, and the deployment continues to serve the claimed configuration.
