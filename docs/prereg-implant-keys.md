# Prereg: training-free implant keys on Metis, CPU replica (written 2026-11-20, committed before any result)

Plan `~/.claude/plans/silly-imagining-lecun.md` (round 1, table row 1 + standing bars). Prior art and the reasons for each
variant: Brain `mojo-neuron/2026-11-20-implants-prior-art.md`. The 2026-11-19 run (`docs/reports/2026-11-19-metis-implants.md`)
is the baseline; its numbers are inputs here, not results. A missed bar is reported as missed; no bar is re-cut after a result.

## Fixed setup

- Model: Metis proto2 `mojo-baro/.work/proto2/metis-63m-proto2.gguf` (5 layers, H 1024). Engine: mojo-neuron CPU forward
  `src/mneuron/fwd.mojo` (qwen3). The spark hook (mojo-baro `serve/implants.mojo`: c_i = dot(x, key_i)/abs(x),
  d = sum gate_i * scale * max(c_i - tau, 0) * value_i, added after the FFN of the layer) is replayed exactly by passing
  `ov = y + d` per position to `forward(..., ml=L, ov=...)`. At layer 4 (the last layer) nothing downstream reads d except
  the logits, so the replica is the spark computation up to float order.
- Rows: the 64 (fact, j) rows of `docs/receipts/metis-implants/metis-cap.json` (right = gold[j], wrong, gap). Prompts: the
  180 prompt id lists of the 2026-11-19 eval (`.work/metis-implants/run-metis-real-L4-s16-g*/req.jsonl`): 20 exact, 60
  paraphrases, 100 interference. Implants-off answers: spark's `implants:0` tokens of the L4-s16 cell
  (`metis-eval-real-L4-s16-g*.json`).
- Recall (exact, paraphrase): the prompt plus the gold ids teacher-forced; correct = argmax equals gold[j] at every gold
  position (equals greedy for the gold prefix). Interference changed: spark's implants-off answer teacher-forced with the
  implants on; changed = argmax differs from the off token at any position.
- Value U[right] (token_embd row) at row norm vnorm 10. Gate = (gap + 2) / ((s_own - tau) * 10 * abs(gamma (U[right] -
  U[wrong]))), s_own = the row's score against its own x (1 for raw cosine, which is the builder's formula).
- tau rule (keys only, per variant, in that variant's score): the smallest of 0.80 0.85 0.90 0.95 0.97 0.98 0.99 0.995 with
  no row reaching it against any x of the 20 facts' prompt + gold positions other than its own; else 0.995.
- Grid: scale 1, 4, 16, 64 at layer 4. Selected cell per variant: highest exact; ties to fewer interference changed, then
  the smaller scale. Control per variant: random keys and values at the real norms (seed 0), same gates, tau and score.
- Wiki rows: layer-4 x of the first 50,000 positions of `mojo-baro/.work/tokq/s20.u16` (Metis tokenizer, checked:
  decode and re-encode equal), windows of 128. C = mean x x^T + lambda I, lambda = 0.01 * trace(C) / H. mu = mean x.

## Parity gate (must PASS before any variant number; `scripts/keystudy-check.sh`)

1. CPU x at the 64 row positions vs the spark capture `.work/metis-implants/cap-metis/L4.f16`: cosine >= 0.999 each.
2. CPU V0 with spark's own file `imp-metis.bin` (set layer 4), scale 16: exact 6/20 +-1, paraphrase 0, interference
   changed 15 +-3 (spark: 6, 0.000, 15). CPU implants-off argmax agrees with spark's off tokens on >= 99% of positions.
3. Mutant: keys taken from x one position earlier: exact <= 2/20 at scale 16.

## Variants (score s(x, key))

| id | key and score | engine |
|---|---|---|
| V0 | raw x at the row position; cosine (baseline, spark's file) | NIMP v1 |
| V1 | centred: (x - mu) and (key - mu), cosine | needs v2 (mu) |
| V2 | whitened cosine: C^-1/2 x vs C^-1/2 key | needs v2 (matrix) |
| V2e | key' = C^-1 key, score dot(key', x) / (abs(key') abs(x)) | NIMP v1 unchanged |
| V4 | the best of V1, V2, V2e by own-row share, plus per-row tau_i = max(tau, max score over the 50k wiki rows + 0.01) | needs v2 (per-row tau) |
| V3 | keys only (deviation from the plan, see below): x at the last country-name token, layer 3, cosine among the 20 subject keys | none |

Deviation from the plan: V3 gets no recall run. The hook at layer 4 is Metis's last layer, so a delta written at the subject
position never reaches the answer position; at layer 3 one attention layer would have to carry it, a different mechanism from
the other variants. V3 reports only whether subject-position x separates the facts (median cross cosine), for a later model.

## Bars (per variant, at its selected cell)

| bar | statement | pass |
|---|---|---|
| K-A share | median own-row weight share over the 64 rows at their own positions (0 when nothing fires) | >= 0.5 |
| K-B exact | exact recall | >= 18 of 20 |
| K-C paraphrase | mean recall over the 60 paraphrases | >= 50 % |
| K-D interference | interference items changed | <= 1 of 100 |
| K-E control | the variant's random control: exact | <= 1 of 20 |

A variant below K-A skips its recall run (reported as NOT RUN, with its share). A variant passing K-A to K-E on CPU and
fitting NIMP v1 goes to one spark confirmation run (plan step 5); a v2-only winner gets a format design note this round.
## Amendment 1 (2026-11-20, before any variant result)

The parity run (gate PASS: exact 6, para 0, changed 15, off agreement 8497/8498, mutant exact 0) printed a post-hoc
diagnostic: at their own position the 20 j = 0 rows (last prompt position) see a median 17 rows firing, the 44 j > 0 rows
(gold positions) only themselves; U[right] wins once it dominates the residual for 64 of 64 rows. The 64-row median of
K-A is therefore 1.0 for V0 and cannot separate variants. K-A is read on the 20 j = 0 rows (median own-row share at the
last prompt position), still >= 0.5; the 64-row median is reported beside it. Nothing else changes.

Predictions (frozen): V0 share about 0.09 (the 2026-11-19 number); V1 and V2 above V0; V2e between V0 and V2; K-C is the
bar most likely missed by every variant.
