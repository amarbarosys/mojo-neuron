# 2026-11-19 Metis implants through spark (baton step 3)

Prereg `docs/prereg-metis-implants.md` (4e9b067, amendments 6646607, 7ee45d1, a81be7f). Engine mojo-baro 68470f6 (lane
`worktree-agent-a6c54149305aac86d`, binary `.work/spimp/spark-arm` sha a6367fb9253feb69), builder `src/causal/implants` (sha 5a446680f3319692),
Metis proto2 GGUF sha f550e84c1c77791c. Harness `tools/implants-harness.py` stage `metis` (5e03c38), `scripts/metis-implants.sh`.
Receipts: `docs/receipts/metis-implants/` (verdict, results, capture rows, build, file hashes), gate `docs/receipts/spark-implants-check.md`.

## Engine side (step 1)

spark now has `BARO_IMPLANTS`, the five request fields, the host hook after the layer's FFN, `BARO_CAPTURE` (field x) and `logits_topk`
(`serve/implants.mojo` + `serve/spark.mojo`). Gate `scripts/spark-implants-check.sh` PASS (2d76685): no file and `"implants":0` byte-equal to the
unmodified spark on the 20 mtp-prompts (every logits row, 33,055 tokens per arm), a k=1 implant moves only its prompt (+2.72 gap, +2.72 at tau
0.9999), the one-layer-early mutant +0.000 (caught).

## Keys (step 2)

Spark capture, not the CPU forward: the capture reads the same Xb buffer the hook reads, stored f16. Proof: the tau 0.9999 arm of the gate still
fires (cosine of key and live x >= 0.9999).

## Verdict (step 3 and 4)

20 facts = the first 20 pool capitals; the unmodified model answered all 20 wrong (every answer starts a `calc` tool call; list in the receipt).
64 rows (one per wrongly predicted gold token). tau rule from keys: max cross cosine 0.9990 (layer 4) and 0.9996 (layer 3), no grid value
qualifies, so tau 0.995 (the prereg fallback). Selected cell layer 4, scale 16.

| bar | value | verdict |
|---|---|---|
| MI-A exact (>= 18/20) | 6/20 | MISSED |
| MI-B paraphrase (>= 50 %) | 0.000 | MISSED |
| MI-D interference (<= 1 of 100 changed) | 15/100 changed (control 0/100); unrelated capitals right 0/40, off 0/40 | MISSED |
| MI-E cost (<= 5 s per fact) | 5.535 s (capture process 110.46 s + builder 0.24 s, 20 facts) | MISSED |
| MI-C control (exact <= 1/20, para <= 5 %) | exact 0/20, paraphrase 0.000 | PASS |
| perplexity (part of M-B) | spark has no teacher-forced NLL path through the hook | NOT RUN |

Not VOID: first tokens moved in every real cell (17 to 39 of 80). Implants-off answers equal across the 8 processes of each arm (0 differ).

| layer/scale | exact | para mean | first token exact | first token para (of 60) | moved (of 80) | interference changed | control exact | control para | control changed | runaway (n = 16000) |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | 0.000 | 0 | 1 |
| 4/1 | 0 | 0.000 | 4 | 0 | 17 | 14 | 0 | 0.000 | 0 | 20 |
| 4/4 | 2 | 0.000 | 6 | 0 | 20 | 14 | 0 | 0.000 | 0 | 22 |
| 4/16 | 6 | 0.000 | 6 | 0 | 20 | 15 | 0 | 0.000 | 0 | 22 |
| 4/64 | 6 | 0.000 | 6 | 0 | 20 | 16 | 0 | 0.000 | 0 | 20 |
| 3/1 | 0 | 0.000 | 3 | 0 | 18 | 15 | 0 | 0.000 | 0 | 21 |
| 3/4 | 3 | 0.000 | 6 | 2 | 28 | 19 | 0 | 0.000 | 0 | 9 |
| 3/16 | 6 | 0.017 | 6 | 8 | 38 | 25 | 0 | 0.000 | 0 | 46 |
| 3/64 | 6 | 0.033 | 6 | 9 | 39 | 27 | 0 | 0.000 | 0 | 36 |

The harness also prints tok/s per cell; those jobs ran beside up to six others, so they are not a timing measure (reference rates are in the gate
receipt: 852 tok/s base, 790 tok/s with a file on, on 16000-token prompts).

## Why it missed (post-hoc, written after the verdict, no bar)

- Keys do not separate the facts. At layer 4 the last prompt position of one capital question has cosine 0.982 to 0.999 (median 0.998) with the
  same position of the other 19: the 13 template tokens after the question dominate the residual. At tau 0.995 a median of 17 of the 64 rows fire on
  each exact prompt and the fact's own row carries a median 9 % of the gate weight. The implant writes a blend of other facts' tokens ("Madriday",
  "Mosynthesis", "Moscow's ..."); 6 facts win. Paraphrases differ more (other words, other length), so their cosine falls below 0.995: 0 recall at
  layer 4.
- Interference has the same cause: the 40 unrelated capitals use the exact template, so the same rows fire on them (15 of 100 changed). The random
  control fires on nothing (0 changed): keys matter, they are only not specific.
- Cost: 107.9 s of the 110.5 s capture is 5 teacher-forced requests that ran on to the 16000-token cap after the gold answer; the prompt + gold steps
  are a few seconds in total (not measured separately: UNVERIFIED). One full Metis update is 168.3 ms (`.work/proto2/run.log`, b 4).
- Runaways: implant-on requests that never emit `<|im_end|>` ran to 16000 tokens (9 to 46 per 180 per cell), which drove the eval from the
  estimated 20 GPU-minutes to about 2.5 hours of shared GPU (prereg amendments 2 and 3).

## Next (not run)

The format keys on raw cosine; on a 1024-wide 5-layer model the template direction swamps it. Candidates, each needing its own prereg: centred keys
(subtract the mean x of the template position before the cosine; needs a mean vector in NIMP or a v2 format), keys at the country-name position with
the value carried forward, or a key that is the difference between the fact's x and the template mean. A key-only check (own-row share of gate weight
>= 0.5 on the 20 exact prompts, from the capture alone) is the cheap falsifier before any GPU eval.
