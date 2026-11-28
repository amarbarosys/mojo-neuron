# Prereg F2b, F27b, F29c: group units at a late layer (written 2026-11-10 before any code or result)

Why new preregs: A2c (causal report) measured single-neuron ablation on Qwythos-9B layer 16 at the bf16 noise floor and the pre-rank sign failing
there ("a late layer is the cheapest next try"). F2, F27 and F29b are committed and unchanged; they never ran on the engine. These three use
groups picked by `prerank` (direct effect on logit(target) - logit(foil)) at layer 28 of 32, measured by `group` (one resident engine
process, metric dld = change of logit(target) - logit(foil), plus KL and dNLL; top-1 token from the engine's token line).
Common: model Qwythos-9B Q4_K_M, pack e11b-qwythos-pack, engine engine-9b-imp, facts `tests/data/capitals.tsv` (50 capitals, target, foil).
Floor = mean |dld| of 5 random 32-neuron groups at gain 0 on the same prompts (seeded), printed before any other number.

## F2b circuit unit test (engine half of F2)
Pin `tests/circuits/capitals-L28.json`: prompts = capitals 1-10; units = prerank top-32 supporters over those 10; E0 = -(mean dld with the units
at gain 0), measured at pin time; fraction 0.5. `nx circuit-test` re-measures E; the "broken model" is the same engine with the pinned units
pre-ablated in the base request too (gain 0 is bit-equal to A3 zero-up surgery, A3 receipt), so their removal can no longer move anything.
Bars: 1. pin refused when E0 < 3 x floor. 2. unchanged engine: |E - E0| <= 5% of E0, test PASS. 3. broken model: test FAIL (E < 0.5 E0).

## F27b memory locator (groups)
Fact = capitals line 1 (France). Prerank on that fact alone; groups = top-k supporters, k in {8, 32, 128}; the first k whose gain-0 ablation changes
the engine's top-1 token on the fact is the edit (the reported surgery command lists the k neurons, op=zero via=up; no GGUF is written in this run).
Check on 5 paraphrases of the France fact and 5 unrelated capitals (`tests/data/facts-f27.tsv`, written with this prereg).
Bars: 1. top-1 changes on >= 4 of 5 paraphrases. 2. all 5 unrelated keep their top-1. 3. one resident engine process per measurement batch, wall time reported.
4. Control: a random group of the same k changes <= 1 of 5 paraphrases.

## F29c self-surgery agent (F29b at layer 28)
F29b unchanged except layer 28 and groups of k in {8, 32, 128} (plant = prerank top-128 supporters of T at gain 8, T/F = first capitals target/foil
inverted: the bad token is the foil). Bars 0-5 exactly as F29b. No GGUF written; `tools/nowrite.sh` guards the agent run.

Reported without a bar for all three: k, floor multiple, per-prompt numbers, wall time. A missed bar is a result.
