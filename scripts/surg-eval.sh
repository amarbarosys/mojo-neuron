#!/usr/bin/env bash
# surg-eval.sh NAME MODEL.gguf [QSET]: one variant on the user path (surg-gen, GPU F32, chat route) against the base run,
# one line appended to RES (default .work/surg/results.tsv):
#   name qset rows RA (generation hit NPRED) MC (> 1 parsed call) KEEP (base non-runaway rows whose ids are equal to base)
#   CLOSE (base non-runaway rows still under the cap with one call) FIX (base runaway rows now under the cap with one call)
# QSET dev (default) or gate; the base run is $S/b-$QSET.jsonl cut at NPRED. Env as surg-gen (SURG_ARGS, CHAT_EXTRA, NPRED
# default 1000). Run inside `gpu-wait run --shared --vram 3`.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
N=${1:?NAME}; M=${2:?MODEL}; Q=${3:-dev}; S=${S:-$HOME/Projects/mojo/mojo-neuron/.work/surg}; RES=${RES:-$S/results.tsv}
export NPRED=${NPRED:-1000} NGL=${NGL:-99}
H=$(cd "$(dirname "$0")" && pwd)
[ -s "$S/b-$Q.jsonl" ] || fail base "$S/b-$Q.jsonl missing"
mkdir -p "$S/runs"; O=$S/runs/$N-$Q.jsonl
"$H/surg-gen.sh" "$M" "$S/$Q.q.txt" "$O" > "$O.log" 2>&1 || fail gen "$(tail -1 "$O.log")"
line=$(jq -rs --slurpfile b "$S/b-$Q.jsonl" --argjson n "$NPRED" --arg name "$N" --arg q "$Q" '
  def ra: (.gen | length) >= $n; def ok: (ra | not) and .ntc == 1;
  ($b | map({key: (.i | tostring), value: (.gen[0:$n] as $g | . + {gen: $g})}) | from_entries) as $B
  | [.[] | . as $r | $B[.i | tostring] as $o | {ra: ($r | ra), mc: ($r.ntc > 1), bra: ($o | ra),
      same: ($r.gen == $o.gen), ok: ($r | ok)}] as $x
  | ($x | map(select(.bra | not))) as $g | ($x | map(select(.bra))) as $bad
  | [$name, $q, ($x | length), ($x | map(select(.ra)) | length), ($x | map(select(.mc)) | length),
     (($g | map(select(.same)) | length) / ([$g | length, 1] | max) * 1000 | round / 1000),
     (($g | map(select(.ok)) | length) / ([$g | length, 1] | max) * 1000 | round / 1000),
     "\($bad | map(select(.ok)) | length)/\($bad | length)"] | @tsv' "$O")
[ -s "$RES" ] || printf 'name\tqset\trows\tRA\tMC\tKEEP\tCLOSE\tFIX\n' > "$RES"
echo "$line" | tee -a "$RES"
