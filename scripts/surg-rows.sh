#!/usr/bin/env bash
# surg-rows.sh RUN.jsonl [NPRED] > ROWS.tsv: labelled decision positions for src/causal/loopcap from a surg-gen run.
# Per row the argument value starts after the first `": "` (4172) that follows <tool_call> (8172). Labels:
#   C  closed rows (one parsed call, under the NPRED cap): the position that predicts the first token holding `"}}`
#   F  the same rows: up to 6 value positions before it (the model continues the value)
#   L  runaway rows (generation hit NPRED): value positions vs+40 .. vs+110 step 10 (inside the copy loop)
# Line: label TAB pos TAB ids (prompt + generated, cut after the last needed position) TAB the engine's next id.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
R=${1:?RUN.jsonl}; N=${2:-3000}; D=$R.d
[ -s "$R" ] || fail run "$R empty"
jq -c '{i, ids, gen, ntc}' "$R" | while read -r o; do
  i=$(jq '.i' <<< "$o")
  jq -r --argjson o "$o" --argjson n "$N" '[.choices[0].logprobs.content[].token] as $tk | $o.gen as $g | ($o.ids | length) as $P
    | ([$g | index([8172])][0]) as $c | select($c != null)
    | ([range($c + 1; $g | length) | select($g[.] == 4172)][0]) as $v0 | select($v0 != null) | ($v0 + 1) as $vs
    | ([range($vs; $g | length) | select($tk[.] | test("\"}}"))][0]) as $e
    | (if ($g | length) >= $n then [range($vs + 40; $vs + 111; 10) | select(. + 1 < ($g | length)) | ["L", .]]
       elif $e != null and $o.ntc == 1 and $e > $vs + 1 then
         [["C", $e - 1]] + [range(0; 6) as $j | ($vs + (($e - 1 - $vs) * $j / 6 | floor)) | select(. < $e - 1) | ["F", .]] | unique_by(.[1])
       else [] end) as $rows | select($rows | length > 0)
    | ($rows | map(.[1]) | max) as $m | (($o.ids + $g)[0:$P + $m + 1] | map(tostring) | join(",")) as $ids
    | $rows[] | "\(.[0])\t\($P + .[1])\t\($ids)\t\($g[.[1] + 1])"' "$D/$i.raw"
done
