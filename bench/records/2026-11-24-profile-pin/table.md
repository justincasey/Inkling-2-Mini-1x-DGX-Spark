### bootstrap: profile=bootstrap spec=dspark cache=on vision=on lanes=default extra=

- plan: `{'slots': 4, 'kv_tokens': 1048576, 'kv_gib': 18.16, 'lanes_at_max_context': 4, 'prefix_entries': 16, 'prefix_gib': 9.47, 'spare_gib': 69.41, 'predicted_ready_available_gib': 70.22}`
- boot 17 s; MemAvailable at ready 71512 MiB; guard minimum 69275 MiB (loading 71530); GPU at ready 46690 MiB, sampled peak 47931.0
- solo prefill 192.385 s of 259915 tokens; lanes 4/4 found, prefill 765.113-770.673 s, wall 783.576 s
- decode c1/c4/c8 90.939/113.42/132.234 tok/s, acceptance 0.5616

### long: profile=long spec=dspark cache=on vision=on lanes=1 extra=

- plan: `{'slots': 2, 'kv_tokens': 2097152, 'kv_gib': 36.29, 'lanes_at_max_context': 2, 'prefix_entries': 8, 'prefix_gib': 24.01, 'spare_gib': 50.62, 'predicted_ready_available_gib': 36.75}`
- boot 21 s; MemAvailable at ready 36902 MiB; guard minimum 35453 MiB (loading 36895); GPU at ready 80944 MiB, sampled peak 81660.0
- solo prefill 1910.089 s of 1042547 tokens; lanes n/a/n/a found, prefill n/a-n/a s, wall n/a s
- decode c1/c4/c8 90.808/99.297/102.313 tok/s, acceptance 0.5439

### max: profile=max spec=dspark cache=on vision=on lanes=default extra=

- plan: `{'slots': 4, 'kv_tokens': 4194304, 'kv_gib': 72.58, 'lanes_at_max_context': 4, 'prefix_entries': 2, 'prefix_gib': 11.84, 'spare_gib': 13.85, 'predicted_ready_available_gib': 12.28}`
- boot 21 s; MemAvailable at ready 11997 MiB; guard minimum 9340 MiB (loading 11603); GPU at ready 106015 MiB, sampled peak 107256.0
- solo prefill 1909.159 s of 1042547 tokens; lanes 4/4 found, prefill 7638.69-7658.199 s, wall 7682.478 s
- decode c1/c4/c8 91.957/112.781/136.393 tok/s, acceptance 0.5801

