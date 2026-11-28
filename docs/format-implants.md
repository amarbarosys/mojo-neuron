# implants.bin v1 (engine `BARO_IMPLANTS`, lane causal owns this file; mechanism in `docs/prereg-implants.md`)

Rank-k side FFN per layer, applied by engine.mojo (qwen35 dense path) after the FFN of that layer. Base weights are never touched. All numbers little-endian f32/u32.

```
header   "NIMP0001" (8 bytes) | u32 h | u32 n_sets
per set  u32 layer | u32 k | f32 tau | keys f32[k*h] | gates f32[k] | values f32[k*h]
```

Keys are stored unit-length (the engine normalises again on load, so a raw key also works). `h` must equal the model's hidden size, layers are 0-based and unique.

Per token at layer l with a set: `x` = the layer's FFN input (output of the FFN RMSNorm, the row A1 captures as field `x`), `c_i = dot(x, key_i) / |x|`,
`delta = sum_i gates_i * max(c_i - tau, 0) * values_i`, added to the residual after the layer's FFN (before steering, graft and capture of the layer's `r`).

Engine knobs: `BARO_IMPLANTS=path` loads the file at start; every request uses it unless it carries `"implants":0`. A loaded file turns batched prefill, speculation
and the megakernel off (the host hook needs the layer loop, as `gain` and capture do). No file, or `"implants":0`, is bit-equal to the unmodified engine
(gate `scripts/implants-check.sh`). Cost: `k*h` multiply-adds per token and set on the host, one device-to-host and one host-to-device copy per token and set.

spark.mojo (dense llama / qwen2 / qwen3 / granite, e.g. Metis; mojo-baro 68470f6) has the same file, knobs and request fields, plus `logits_topk` and
`BARO_CAPTURE=DIR` with field `x` only (`BARO_CAPTURE_LAYERS`; the row the hook reads, stored f16 as A1). A loaded file or a capture turns batched prefill
off; no file and `"implants":0` are byte-equal to the unmodified spark (gate `scripts/spark-implants-check.sh`, receipt `docs/receipts/spark-implants-check.md`).
