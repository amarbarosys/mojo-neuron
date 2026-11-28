# Prereg: Metis neuron surgery against runaway repeats (lane metis-surgery, 2026-11-21)

Brief `.work/briefs/2026-11-21-metis-surgery.md`. Frozen before any intervention result. A missed bar stays missed.

## Model, path, fault
- Metis x4096 (qwen3, 5 layers, h 1024, 16 heads, FF 2816, vocab 8192), `mojo-baro/.work/mx/gate/metis-73m-x4096.gguf` (F32).
- Path = the toolgate's: llama-server (llama.cpp 3057bb66c) `-ngl 99` F32, `/v1/chat/completions` with the metis-chat
  system turn and tools, greedy. `scripts/surg-gen.sh` replays the first assistant message (F1 happens before any tool result).
  The raw `/completion` route does NOT reproduce F1 (row 42 closes after 2 calls): llama-server's tool-call grammar is part of it.
- F1 on this path is one family, a copy loop that never closes the argument value: row 42 writes `"lookup` + a lone `"` (34,
  p 0.11) where training closes with the merged `"}}` (2166); the grammar forbids its next wish (` red.`) and offers `}}` `,`
  -> 166 parsed brain_ask calls; with `parallel_tool_calls:false` it pads whitespace to the cap instead. Rows 12 and 52 copy
  loops inside the code value and inside `<think>`.

## Sets and baseline (measured, the bars below are checked against these)
- dev = 266 held-out toolgen questions whose subject pair is not in the toolgate (js pairs 31-64, brain 21-33, all calc).
  Base, NPRED 1000: RA (rows whose message hits the cap) 34, MC (> 1 parsed call) 2, KEEP 1.000, CLOSE 0.944.
  Floor: two base reruns (NP 8 and NP 1) are equal to the id (KEEP 1.000): any KEEP below 1 is the edit.
- gate = the 56 toolgate questions. First message, NPRED 3000: RA 3 (rows 12, 42, 52); row 42 ntc 166. Never fitted on.
- Seen before this prereg (exploratory, not results here): loopcap L-vs-F neuron ranking and dev probe AUROC (L3 0.967).

## Screen bars (dev, NPRED 1000, scripts/surg-eval.sh), per arm
- WORKS: RA <= 17 and KEEP >= 0.80 and CLOSE >= 0.90, and the method's control arm has RA >= 30.
- PARTIAL: RA <= 27 and KEEP >= 0.80. Otherwise NO. M0 arms have no control; the rest of the bar applies.

## Arms (all inputs fixed now)
- M0 decode/harness references, no model change: M0a `parallel_tool_calls:false`; M0b DRY (dry_multiplier 0.8, dry_base
  1.75, dry_allowed_length 2, dry_penalty_last_n -1); M0c repeat_penalty 1.1, repeat_last_n 64.
- M2 ablation, zero ffn_up rows (surgery via=up), neurons = dev.rank.tsv by |d| (L vs F):
  A8 = L1:1874 L3:2475 L4:38,1068,2052,134,484,602. A32 = top 32 (L0:1719,1685 L1:1874,1756,2461,2282,1423,1537
  L2:2275,2704 L3:2475,2505 L4:38,1068,2052,134,484,602,2622,2711,1213,2787,806,1662,1097,1817,921,2667,696,1625,2019,538).
  Controls (layer-matched, awk srand(1), outside the top 200): R8 = L1:862 L3:2210 L4:2143,1396,1200,2663,2314,1997;
  R32 = L0:2602,1672 L1:862,1630,2084,2215,1228,935 L2:2193,284 L3:2210,2351 L4:2143,1396,1200,2663,2314,1997,444,337,2561,
  2444,1265,1986,1125,1816,1960,845,1666,2693,440,2244. Gain arm G8: the A8 down columns scaled by 0.5 (control: R8 x 0.5).
- M3 steering, llama.cpp control vector at layer 3 (after block 3): v = -s * dir3 (dir3 = mean_L - mean_F residual,
  |dir3| 71.6, mean |r3| 142.5), s in {0.1, 0.25, 0.5} (S10, S25, S50). Control SR: unit(W_down col L3:2210) * 0.25 * 71.6.
- M4 implant, rank 1 keyed on the loop detector neuron L4:2052 (mean act L 12.16, F -0.24): its down column += beta *
  unit(output_norm * U[2166 `"}}`]), beta = rel * 190 / 12.16 (190 = mean |r4|), rel in {0.1, 0.25, 0.5} (I10, I25, I50).
  Control IR: the same vector on L4:1578 (the most active L4 neuron with |d| < 0.3, mean L 4.47, F 3.04), beta = 0.25 * 190 / 4.47.
- M5 probe: detector check on the unseen gate rows: dir3 from dev scores gate L vs F positions; PASS iff AUROC >= 0.90.
  Steering along it is M3 (difference-of-means probe = the same direction).
- M6 attention heads: screen all 80 single-head ablations (surgery op=head) on a 68-row subset (the 34 dev runaway rows +
  34 dev non-runaway rows, awk srand(4)), NPRED 600. H1 = the head with the lowest RA among KEEP >= 0.80 (ties: higher KEEP)
  then scored on full dev with the screen bar; control HR = random head L4 H3 (awk srand(2)). One winner of 80 is a
  selected number: H1 also needs >= 2 of the 3 gate runaway rows fixed to count.

## Gate on a kept edit (the best WORKS arm, one run each)
1. Full toolgate (mojo-baro metis-toolgate.sh 30 20 10 0, GPU F32): used >= 51/56 (base 50).
2. Row 42: <= 2 calls in its message. 3. llama-perplexity on proto2 tail.txt c 4096: PPL <= 28.65 (base 28.1741; ln-ratio =
   test_bpb +0.5%). 4. Top-1 agreement vs unedited (llama-perplexity --kl-divergence "Same top p") >= 98.0%.
5. Random-edit control arm: its dev RA from the screen >= 30.
No WORKS arm -> no kept edit; the report names the best PARTIAL and why.

## Budget
<= 120 GPU-minutes in total (shared, <= 3 GB VRAM); every job under `gpu-wait run --timeout`. Counted from gpu-wait receipts.

## Amendment 1 (after M0b failed, before its rerun)
llama.cpp 3057bb66c rejects `dry_penalty_last_n: -1` (HTTP 400 "Value must be between 0 <= value"), so all 266 M0b
requests failed and M0b has no result. M0b reruns with `dry_penalty_last_n: 4096` (the whole context, what -1 meant).
Nothing else changes. Seen before this amendment: M0a, M0c, A8 screen lines.
