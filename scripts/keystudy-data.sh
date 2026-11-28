#!/usr/bin/env bash
# keystudy-data.sh [WORK] [OUT]: inputs of src/causal/keystudy.mojo (docs/prereg-implant-keys.md) from the 2026-11-19 Metis
# implants run: prompts.tsv (kind fact form prompt-ids off-ids on-ids; spark L4-s16 cell), rows.tsv (fact j rec right wrong
# gap) and golds.tsv. Prompt order and ids come from the run's own req.jsonl, so the CPU replica sees spark's exact inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-.work/metis-implants}; O=${2:-.work/keystudy}; mkdir -p "$O"; : > "$O/prompts.tsv"
for g in $(seq 0 17); do
  [ -f "$M/metis-eval-real-L4-s16-g$g.json" ] || { echo "FAIL data: no $M/metis-eval-real-L4-s16-g$g.json"; exit 1; }
  paste <(jq -c 'select(.implants==0) | .prompt' "$M/run-metis-real-L4-s16-g$g/req.jsonl") \
        <(jq -c '.[] | select(.L==-4) | [.k, .toks]' "$M/metis-eval-real-L4-s16-g$g.json") \
        <(jq -c '.[] | select(.L==4) | .toks' "$M/metis-eval-real-L4-s16-g$g.json") \
  | jq -R -r 'split("\t") | (.[0]|fromjson) as $p | (.[1]|fromjson) as $k | (.[2]|fromjson) as $on |
      [$k[0][0], ($k[0][1]|tostring), (if $k[0][0]=="f" then ($k[0][2]|tostring) else "0" end), ($p|map(tostring)|join(",")),
       ($k[1]|map(tostring)|join(",")), ($on|map(tostring)|join(","))] | join("\t")' >> "$O/prompts.tsv"
done
C=docs/receipts/metis-implants/metis-cap.json
jq -r '.items[] | [.fact,.j,.rec,.right,.wrong,.gap] | map(tostring) | join("\t")' "$C" > "$O/rows.tsv"
jq -r '.golds | to_entries[] | [(.key|tostring), (.value|map(tostring)|join(","))] | join("\t")' "$C" > "$O/golds.tsv"
n=$(wc -l < "$O/prompts.tsv"); [ "$n" -eq 180 ] || { echo "FAIL data: $n prompts, want 180"; exit 1; }
echo "PASS keystudy-data: 180 prompts, $(wc -l < "$O/rows.tsv") rows, $(wc -l < "$O/golds.tsv") golds -> $O"
