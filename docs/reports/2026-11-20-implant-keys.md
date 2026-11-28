# Implant keys on Metis: no variant separates the facts at the answer position; the subject token does

Prereg `docs/prereg-implant-keys.md` (12f87ca, amendment 1 34a874d). Engine: CPU replica `src/causal/keystudy.mojo`
(f661533 + the margin/V3 report, binary sha b2ea7128), real Metis proto2 weights (P31: real, not stub). Receipts:
`docs/receipts/implant-keys/` (parity.log, run.log, files.sha). Plan `~/.claude/plans/silly-imagining-lecun.md` step 1-4;
step 5 (spark confirmation) NOT RUN: no variant reached it.

## Verdict

Every variant MISSED K-A (own-row share at the last prompt position >= 0.5), so K-B to K-E were NOT RUN for any of them.

| variant | j=0 own-row share (K-A) | tau (rule) | max cross score | j=0 rows separable by a per-row threshold (post-hoc) |
|---|---|---|---|---|
| V0 raw cosine | 0.089 MISSED | 0.995 | 0.99905 | 20 of 20, margin min 0.00095, median 0.0012 |
| V1 centred on the wiki mean | 0.086 MISSED | 0.995 | 0.99910 | 20 of 20, median 0.0011 |
| V2 whitened cosine (C from 50k wiki rows) | 0.078 MISSED | 0.995 | 0.99941 | 20 of 20, median 0.0009 |
| V2e C^-1 key on raw x (NIMP v1) | 0.000 MISSED | 0.80 | 0.542 | 3 of 20 (own scores fall below tau: nothing fires) |
| V4 = V1 + per-row tau from wiki rows | 0.086 MISSED | per row | | same as V1: wiki rows never reach the facts' scores |
| V3 keys only, subject token | not a bar | | | cross-fact cosine median 0.815 (layer 3), 0.819 (layer 4) vs 0.998 at the last prompt position |

Frozen predictions: V0 about 0.09 HELD (0.089). V1 and V2 above V0 MISSED (both below). V2e between V0 and V2 MISSED
(0.000). K-C most likely missed: not reached.

## Parity gate (PASS, before any variant number)

CPU x vs spark capture at the 64 rows: min cosine 0.99996. Spark's own file replayed at scale 16: exact 6, paraphrase 0,
interference changed 15 (spark: 6, 0.000, 15); implants-off argmax agrees with spark's tokens at 8497 of 8498 positions.
Mutant (keys one position early): exact 0. 17,562 positions, 83 s, 300 MB RSS; the full run with 50,000 wiki rows 217 s,
1.0 GB.

## What the numbers say

1. **The 2026-11-19 cause holds, but only at the first answer token.** At the last prompt position (j = 0) 17 rows fire;
   at the 44 gold positions after it (j > 0) each row fires alone. The value is not at fault: U[right] wins when it
   dominates the residual for 64 of 64 rows. The original K-A (median over 64 rows) read 1.0 for V0, hence amendment 1.
2. **Centring and whitening do not open the gap.** The 20 template prompts differ in the fourth decimal of the cosine in
   every basis tried. Per-row thresholds would separate all 20 exact prompts (margin about 0.001), which would buy exact
   recall at the price of paraphrase recall by construction: a paraphrase's x is further away than any other fact's.
3. **The entity is visible at the subject token.** Cross-fact cosine 0.82 there vs 0.998 at the answer position: the
   model has not moved the country into the last position's FFN input by layer 4 (5 layers, 63M). This is ROME's site.
   On Metis the hook sits in the last layer, so a value written at the subject position cannot reach the answer.

## Deviations, disclosed

- Interference item u57 (a 16000-token runaway answer) is teacher-forced to 2048 tokens.
- V3 runs keys only, as the prereg states, and was added after the first run had printed V0-V4 (the first run omitted it).
- The margin column is post-hoc; it decides nothing here and feeds the next prereg.

## Next (its own prereg)

A two-position implant, training-free: an entity key at the subject token (separates at 0.82) arms the row; a slot key at
the answer position (shared by all facts, low tau) fires the armed row's value. Keys-only falsifier first on the CPU
replica: arming precision on exact + paraphrase prompts, slot recall on paraphrase answer positions. Needs a per-sequence
state in the hook (engine change, NIMP v2), so the CPU replica decides before any engine work.
