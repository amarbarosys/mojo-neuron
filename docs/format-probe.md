# Probe file (loopcap probe, version 1)

Little endian, 24 + 4h bytes, nothing else: int32 magic 0x424F5250 ("PROB"), int32 version 1, int32 layer, int32 h,
f32 thr, f32 bias, f32 u[h] (unit vector).
Score of one position: `u . x - bias`, with x the residual after block `layer` (before the next block). Fire when the score is above `thr`.
Fit (`loopcap probe REC.f32 REC.lab SPLIT A B LAYER OUT.bin [rand SEED]`): tune records only, `u = unit(mean_A - mean_B)`, `bias = u . (mean_A + mean_B) / 2`.
`thr` = smallest value with at most 2 % of the tune B records above it. SPLIT column 1 is the label for a tune record and `X` for a hold record.
`rand SEED`: u is a random unit vector (xorshift64 seeded SEED * 2654435761 + 1, sum of 12 uniforms per component), thr gives the tune A fire rate of the fit.
Records: 5 x 2816 FFN activations then 5 x 1024 residuals (f32); the residual after block l starts at float 14080 + l * 1024 (h = 1024, 5 layers, built in).
`loopcap score PROBE.bin REC.f32 REC.lab` prints `seq TAB score TAB thr` per record (the CPU reference for the engine's per-token dot).
