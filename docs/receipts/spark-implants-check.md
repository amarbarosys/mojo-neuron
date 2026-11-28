## spark BARO_IMPLANTS gate (scripts/spark-implants-check.sh, 2026-11-19)

Model Metis proto2 (`mojo-baro/.work/proto2/metis-63m-proto2.gguf`), pack `.work/spark-metis/pack` (q8, f32 activations), profile TMAX 32768.
20 mtp-prompts as user turns of the Metis chat template, n = 16000, stop `<|im_end|>`; 33,055 generated tokens per arm (2 prompts ran to 16000).
Binaries (sha256 prefix): spark-base e7274c0d5c9ea6a8 (HEAD cd5bc55 spark.mojo, unmodified), spark-arm a6367fb9253feb69, spark-mut 91d6b700a6e0a1ae
(`-D BARO_IMP_MUTANT=1`), builder `.work/implants` 5a446680f3319692. Layer 4 (last), k = 1, tau 0.95.

```
BARO_IMPLANTS: .../k1.bin 1 sets
prompts 20, generated tokens min 2 max 16000 total 33055; p01 gap right-wrong -2.647, change: k1 +2.719, tau 0.9999 +2.715, mutant +0.000
PASS spark-implants-check: no file and implants:0 byte-equal to the unmodified spark on 20 prompts, the k=1 implant moves only its prompt, key cos >= 0.9999, mutant caught
```

Every logits row (sha256 per row) and every id equal: arm without a file vs base (batched prefill on); arm with the file and `"implants":0` vs base at
`BARO_PREFILL_ROWS=0`; arm with the p01 implant on the 19 other prompts. Reference decode rates (top_logprobs + per-row dump on, not a timing protocol):
base 852 / 861 tok/s, arm no file 850 / 859, file loaded and on 790 / 803 on the two 16000-token prompts.
