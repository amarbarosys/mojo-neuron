# No weight edit fixed Metis's runaway loops: they are knife-edge attractors, and row 42 is triggered by the tool-call grammar

Prereg `docs/prereg-metis-surgery.md` (0541806, amendment 1 1a98287). Lane metis-surgery, 2026-11-21.
GPU: 27.4 wall-minutes over 12 shared jobs (<= 3 GB VRAM), from `gpu-wait stats`; budget 120.

## Result
Twenty prereg arms across six method families. None met the WORKS bar (dev runaways <= 17 of 266, KEEP >= 0.80,
CLOSE >= 0.90, control >= 30). None met PARTIAL either. So no edit is kept and the toolgate was not run. The nearest miss
is steering against the loop direction at layer 3 (S25): runaways 34 -> 17 and CLOSE 0.909, but only 51% of the healthy
rows keep their exact output. A random control vector of the same size (SR) breaks 24 of the 34 loops too. It also creates
21 new loops where S25 creates 6.

## What F1 is on the user path
- The toolgate path is llama-server `/v1/chat/completions` with tools, greedy, GPU F32. The raw `/completion` route does not
  reproduce it: there, row 42 closes after 2 calls. The tool-call grammar is part of the fault.
- Row 42, step by step. The model writes `"query": "lookup`. The next token is flat: unconstrained top is `s` (-2.00), then
  `"` (-2.24) and ` and` (-2.41). The healthy dev rows close with `"}}` (2166, 164 of 219) or `"}` (2004, 55). Here `"}}` is not in the top 10
  and `"}` sits at -4.40.
  The chat route takes the lone `"`. After that, the grammar forbids the model's next wish (` red.`) and offers `}}` then
  `,` then a new `{"name": ...` object. The copies then run at high probability: 166 to 222 parsed calls.
- With `parallel_tool_calls:false` (M0a) it still runs to the cap, padding whitespace after `}}`. Runaways stay at 34.
- The family is wider than row 42. First messages that hit the cap: 3 of 56 gate rows (12: a path copied inside run_js
  code, 42, 52: a sentence copied inside `<think>`) and 34 of 266 dev rows (mostly `"vvvv`, `"lobeeee`, repeated code).
  Calc dev questions are also routed to brain_ask or run_js (the toolgate runs NCALC=0).

## Verdict per method (dev set, NPRED 1000; base RA 34, KEEP 1.000, CLOSE 0.944)
| method | arm | RA | KEEP | CLOSE | FIX | verdict |
|---|---|---|---|---|---|---|
| M0 decode | M0a parallel_tool_calls false | 34 | 1.000 | 0.944 | 0/34 | NO |
| | M0b DRY 0.8/1.75/2/4096 | 32 | 0.685 | 0.935 | 4/34 | NO |
| | M0c repeat_penalty 1.1/64 | 22 | 0.418 | 0.897 | 22/34 | NO (KEEP, CLOSE) |
| M1 contrast | loopcap L vs F, 1,713 positions, parity 1688/1713 | - | - | - | - | top units L4 N38, N1068, N2052 (d 2.1 to 2.5); 15 of 22 with abs(d) > 1.5 in L4 |
| M2 ablation | A8 / ctl R8 | 35 / 38 | 0.841 / 0.940 | 0.935 / 0.927 | 2 / 0 | NO |
| | A32 / ctl R32 | 36 / 35 | 0.703 / 0.780 | 0.935 / 0.940 | 2 / 4 | NO |
| | G8 gain 0.5 / ctl GR8 | 35 / 37 | 0.935 / 0.970 | 0.935 / 0.931 | 2 / 0 | NO |
| M3 steering | S10 / S25 / S50 | 25 / 17 / 20 | 0.737 / 0.513 / 0.358 | 0.914 / 0.909 / 0.871 | 14 / 23 / 25 | NO (KEEP) |
| | ctl SR | 31 | 0.435 | 0.866 | 24/34 | control |
| M4 implant | I10 / I25 / I50 | 32 / 39 / 60 | 0.901 / 0.677 / 0.513 | 0.922 / 0.845 / 0.750 | 8 / 19 / 20 | NO |
| | ctl IR | 9 | 0.198 | 0.211 | 6/34 | control (closes at once: broken) |
| M5 probe | dir3 from dev on unseen gate rows | - | - | - | - | AUROC 0.993 (16 L vs 285 F) PASS |
| M6 heads | 80 single heads, 68-row subset, NPRED 600 | 7 to 34 | | | | mean RA per layer 24.8 to 26.8 of 34 |
| | H1 = L4H3 on dev (gate) | 32 (3/56) | 0.754 | 0.918 | 6/34 (0/3) | NO |

## What the numbers say
- **Correlates are not causes.** The neurons that track the loop state best (M1) change nothing when zeroed (M2): A8
  scores 35 against its random control's 38. The detector itself is excellent (M5, AUROC 0.993 on rows never fitted).
  It reads the state; it does not drive it.
- **The loops are fragile, but the healthy rows are too.** Almost any edit breaks a quarter to two thirds of the loops.
  Random control vector: 24/34 fixed. Average single-head ablation: about 9 fewer runaways net (subset RA ~25 of 34). But every such edit also changes the healthy
  rows' greedy output (KEEP) and seeds new loops. Net RA moves only where the edit is specific: S25 against SR (17 against
  31) is the one place where the direction itself counts, and it still rewrites half the healthy outputs.
- **The selected head is the random head.** The prereg's winner rule picked L4H3. That is exactly the head the
  random-control draw had already chosen. One file, two runs: RA 32 and 33. The noise floor is at least one row, not the
  zero that two base reruns showed.
- **Implant keyed on the loop detector (M4) is weak at doses that keep the model.** I10 keeps 90% of outputs and fixes
  8/34. Larger doses close values too early (CLOSE 0.845, then 0.750).

## Not shown and next
- No toolgate, PPL or agreement numbers: per the prereg there was no WORKS arm to gate.
- A post hoc gate check (labelled, not a result): S25 and SR both fix row 42 on its first message (1 call, 32 tokens),
  and neither fixes rows 12 or 52.
- Open: the chat route took `"` at row 42's decision while teacher-forced `/completion` at the same prefix ranks `s`
  first (0.24 nats apart). Not chased.
- Falsifier for "no edit works": a single-direction or neuron edit with KEEP >= 0.8 and RA <= 17 on this dev set. The
  cheapest fix is outside the weights. A per-message call cap in metis-chat (mojo-baro Next 2) ends row 42. A
  value-length or repetition stop in the harness ends rows 12 and 52. Training data that also shows the lone-`"` close
  spelling attacks the trigger.

## Files
Tools: `src/causal/loopcap.mojo`, `src/causal/surgery.mojo` (neuron lists, op=head), `src/cvec.mojo` (file:),
`scripts/surg-{gen,rows,eval,arms,screen}.sh`. Receipts (main checkout): `.work/surg/results*.tsv`, `.work/surg/runs/`,
`dev.rank.tsv`, `gate.m5.txt`.
