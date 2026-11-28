# Prereg B3b: cross-model map, fixed fit (written 2026-11-10 before any code change or run)

B3 (`docs/prereg-b3.md`, unchanged) missed with held-out R2 -0.31. Its own post-hoc `--skip0` diagnostic (drop position 0, the attention-sink row with a
massive residual) gave +0.20 on 300 windows. B3b changes the fit, not the bars:
1. position 0 of every window is dropped by default (`--keep0` restores it);
2. X and Y are centered with the means of the fit rows (an intercept), and the held-out score uses those same means;
3. lambda (relative to mean diag) is picked from {1e-4, 1e-3, 1e-2, 1e-1, 1} on a validation slice = the last 10 % of the fit windows, then the map is
   refitted on all fit windows with that lambda; the held-out 10 % is never seen before the final score;
4. `--out PREFIX` saves the map (hb x ha f32), both means and the chosen lambda, for F5.
Same pair, layers, corpus, 800 windows of 128 tokens, 512 sampled neurons as B3.

## Bars (B3's, unchanged)
1. held-out R2 >= 0.50; shuffled control R2 <= 0.05.
2. neuron match: mean top-1 cosine through the real map >= 1.5 x through the control map.
Reported without a bar: the chosen lambda, validation R2 per lambda, R2 with position 0 kept (`--keep0`) as the ablation of change 1.
