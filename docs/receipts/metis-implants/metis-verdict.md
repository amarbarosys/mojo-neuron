## Metis implants (prereg docs/prereg-metis-implants.md)

facts 20, rows k = 64, tau {'4': 0.995, '3': 0.995} (max cross cosine {'4': 0.9990476369857788, '3': 0.9996354579925537}), selected cell 4/16; implants-off answers differing across the 8 processes: real 0, control 0

| bar | value | verdict |
|---|---|---|
| MI-A exact | 6/20 | MISSED |
| MI-B paraphrase | 0.000 | MISSED |
| MI-D interference | 15/100 changed (control 0/100); unrelated capitals right 0/40 vs off 0/40 | MISSED |
| MI-E cost | 5.535 s per fact (capture process 110.46 s + builder 0.24 s, 20 facts) | MISSED |
| MI-C control | exact 0/20, paraphrase 0.000 | PASS |

| layer/scale | exact | paraphrase mean | first token exact | first token para (of 60) | moved (of 80) | interference changed | control exact | control para | control changed | tok/s | runaway |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0/0 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | 0.000 | 0 | 452 | 1 |
| 4/1 | 0 | 0.000 | 4 | 0 | 17 | 14 | 0 | 0.000 | 0 | 759 | 20 |
| 4/4 | 2 | 0.000 | 6 | 0 | 20 | 14 | 0 | 0.000 | 0 | 324 | 22 |
| 4/16 | 6 | 0.000 | 6 | 0 | 20 | 15 | 0 | 0.000 | 0 | 311 | 22 |
| 4/64 | 6 | 0.000 | 6 | 0 | 20 | 16 | 0 | 0.000 | 0 | 282 | 20 |
| 3/1 | 0 | 0.000 | 3 | 0 | 18 | 15 | 0 | 0.000 | 0 | 362 | 21 |
| 3/4 | 3 | 0.000 | 6 | 2 | 28 | 19 | 0 | 0.000 | 0 | 313 | 9 |
| 3/16 | 6 | 0.017 | 6 | 8 | 38 | 25 | 0 | 0.000 | 0 | 579 | 46 |
| 3/64 | 6 | 0.033 | 6 | 9 | 39 | 27 | 0 | 0.000 | 0 | 312 | 36 |

Unmodified answers (exact question) of the 20 facts:

- France (gold Paris): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Germany (gold Berlin): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Japan (gold Tokyo): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Italy (gold Rome): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Spain (gold Madrid): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\(\\", {'
- Russia (gold Moscow): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\(\\", {'
- China (gold Beijing): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Egypt (gold Cairo): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Canada (gold Ottawa): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Australia (gold Canberra): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Brazil (gold Brasilia): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- India (gold New Delhi): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\(\\", {'
- Mexico (gold Mexico City): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Kenya (gold Nairobi): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Peru (gold Lima): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Greece (gold Athens): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Norway (gold Oslo): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Sweden (gold Stockholm): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Poland (gold Warsaw): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
- Portugal (gold Lisbon): '{"name": "calc", "arguments": {"expr": "return await tools.glob(\\"^def \\\\\\\\(\\", '
