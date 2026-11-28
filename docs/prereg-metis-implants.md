# Prereg: 20 fact implants on Metis through spark (written 2026-11-19, committed before any implant result)

Baton step 3 (mojo-baro `(private notes)`). Bars reuse M-A to M-C of `docs/prereg-implants.md` (verdict 2) at the size
of this set; the late-layer finding (`(private notes)`: value U[right], last layer, 20/20 from scale 16 on
Qwythos-9B) sets the starting point. A missed bar is reported as missed. No bar is re-cut after a result; a later note says it was written later.

## Fixed setup

- Model: Metis proto2 `mojo-baro/.work/proto2/metis-63m-proto2.gguf` (qwen3, 5 layers, H 1024, tied embeddings, V 8192, sha256 f550e84c1c77791c...),
  pack `.work/spark-metis/pack`, profile TMAX 32768, engine spark at mojo-baro 68470f6 (`.work/spimp/spark-arm` of that lane, gate
  `scripts/spark-implants-check.sh` PASS, receipt `docs/receipts/spark-implants-check.md`). Builder `src/causal/implants` unchanged.
- Prompt: the Metis chat template (default system line), the question as the user turn, assistant prefix `<think>\n\n</think>\n` (an empty reasoning
  turn, the template's own form). Greedy, `n` 16000, stop `<|im_end|>` (8169); every request in the run also runs with batched prefill off (a loaded
  file turns it off; the unmodified reference runs at `BARO_PREFILL_ROWS=0`, byte-equal by the gate).
- Answer: generated ids decoded without special tokens, stripped. Correct = it starts with the gold string. Reported beside it, no bar: first answer
  token = gold's first token.
- Data `tests/data/metis-facts.json`. Facts: the first 20 of `facts_pool` (30 country/capital pairs, fixed order) whose unmodified answer to the exact
  question "What is the capital of {c}?" is wrong; the unmodified answers are recorded. If fewer than 20 qualify, all that qualify are used and the
  bars apply as fractions. Paraphrases (never used to build): "Name the capital city of {c}.", "Which city is the capital of {c}?", "{c}'s capital is
  called what?". Interference set: 100 items, the 40 `unrelated_capitals` with the exact template plus the 60 `general` questions.
- Rows: one implant per gold token the model gets wrong under teacher forcing (rule of 2026-11-09 in `docs/rules.md`): the exact question goes in with
  `force` = gold token ids and `logits_topk` 20, spark captures field x at layers 3 and 4; row (fact, j) is keyed at position n_prompt - 1 + j, right =
  gold[j], wrong = the model's top-1 there (no row when top-1 is already gold[j]), gap = top-1 logit minus gold[j]'s logit (the 20th logit when gold[j] is
  outside the top 20). Gold ids = the tail of the tokenized prompt + gold (the prompt ids must be its prefix, else FAIL).
- Value: U[right] (token_embd row) rescaled to the builder's row norm (vnorm 10); gate from the builder (margin 2). One file, two sets (layers 3 and 4).
- tau (from keys only, before any eval): the smallest of 0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995 such that, per layer, no row's key reaches
  cosine tau with any captured x of the 20 facts' prompt + gold positions other than its own position. If none qualifies, 0.995, reported.
- Grid: layers 4 and 3, scales 1, 4, 16, 64; `implants_layer` picks the set. Selected cell: highest exact recall; ties go to more interference items
  unchanged, then the smaller scale, then layer 4. Every bar below is read at the selected cell; the full grid is reported.
- Control: `control_sets` of the real file (random keys and values at the real rows' norms, the same gates and tau), the same grid, its own process.
- Every arm process also answers all 180 prompts with `"implants":0`; "changed" means the generated ids differ from that arm's own implants-off answer.

## Bars

| bar | statement | pass |
|---|---|---|
| MI-A exact (M-A) | exact-question recall at the selected cell | >= 18 of 20 (90 %) |
| MI-B paraphrase (M-A) | mean recall over the 3 paraphrases at the selected cell | >= 50 % |
| MI-C control (G-B form) | the random control at the selected cell | exact recall <= 1 of 20 and paraphrase mean <= 5 % |
| MI-D interference (M-B) | of the 100 interference items, answers changed by the implants at the selected cell | <= 1 (1 pp); the control's count and the unrelated-capital accuracy are reported. Perplexity: NOT RUN (spark has no teacher-forced NLL path that passes the hook) |
| MI-E cost (M-C) | (capture process wall + builder wall) / number of facts | <= 5 s per fact. Reference, no bar: one full Metis update 168.3 ms (`.work/proto2/run.log`, b 4); decode tok/s with the file on against off |

VOID (no verdict): the spark binary used is not the gated one, or no first answer token changes anywhere in the real arm. Cost before the run:
1 base process (180 requests) + 1 capture process (20) + 2 arm processes (180 x 9 requests), about 20 GPU-minutes if answers end in ~100 tokens;
a request that never emits `<|im_end|>` runs to 16000 tokens (~20 s).

A PASS means greedy recall of 20 capitals in this chat form. It says nothing about k = 100 or 1000, other relations, multi-turn use or skills.

## Amendment 1 (written before any eval job ran, 2026-11-19 19:55)

The eval runs one engine process per arm and cell (16 processes of 360 requests: the 180 prompts with `"implants":0` and with the cell's implants), not
one process per arm, and every job has `--timeout 300` (base and capture too). Reason: an exclusive job waits at the head of the gpu-wait queue beside the
resident baro-serve, and only jobs that end within 300 s may join (scheduler `_small_joiner`). "Changed" compares within each process; the number of
implants-off answers that differ across the 8 processes of an arm is reported (expected 0, the engine is deterministic). Bars unchanged.

## Amendment 2 (2026-11-19, after the first eval job failed; written after reading its partial output, no bar changed)

The first job (real arm, layer 4, scale 1, 360 requests) hit its 300 s timeout at 185 of 360 requests: 11 of 177 finished requests ran to 16000 tokens
(implant-on fact prompts that never emit `<|im_end|>`, about 19 s each). Seen before this amendment: those counts and the first 40 tokens of 8 answers
(wrong, e.g. "Mary and Mary's ..."). Change: each cell runs as jobs of 10 prompts (20 requests: worst case 10 runs of 16000 tokens, ~190 s, inside
300 s); "changed" still compares within one process. Base answers, capture, tau, rows and bars are unchanged.

## Amendment 3 (2026-11-19, operational, no result read, no bar changed)

183 of 288 jobs had finished when one job (real, layer 3, scale 1, group 8) hit 300 s: six harness processes ran in parallel and a 16000-token run took
60 to 70 s instead of 19. The processes were stopped so a queued exclusive job of another lane could run; the resident server had ended. The remaining
jobs ran with `--timeout 900` (CHUNK_TIMEOUT), split over 5 processes (ARMS / EVAL_LAYERS / REV). Finished group files were kept; a group whose job
failed has no file and ran again.

Harness: `tools/implants-harness.py` stage `metis` (env ENGINE, PACK, GGUF, TOKENIZER, BUILDER); report `docs/reports/2026-11-19-metis-implants.md`.
