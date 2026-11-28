#!/usr/bin/env bash
# surg-arms.sh: build the model files and control vectors of docs/prereg-metis-surgery.md (CPU, seconds) into $S/ed,
# then print one line per arm: NAME MODEL [SURG_ARGS] for scripts/surg-screen.sh. Inputs: $S/base.gguf, $S/dev.dir3.f32.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
S=${S:-$HOME/Projects/mojo/mojo-neuron/.work/surg}; B=$S/bin; E=$S/ed; NX=${NX:-$HOME/Projects/mojo/mojo-neuron/.work/nx}
mkdir -p "$E"; [ -f "$S/base.gguf" ] && [ -s "$S/dev.dir3.f32" ] || fail input "base.gguf or dev.dir3.f32 missing in $S"
zero() {  # NAME "L:n,n L:n,..." -> $E/NAME.gguf, one surgery copy per layer
  local cur=$S/base.gguf k=0
  for u in $2; do k=$((k + 1)); "$B/surgery" "$cur" "$E/$1.$k.gguf" layer="${u%%:*}" neuron="${u#*:}" op=zero > /dev/null; cur=$E/$1.$k.gguf; done
  mv "$cur" "$E/$1.gguf"; rm -f "$E/$1".[0-9]*.gguf
}
scale() {  # NAME K "L:n,n ..." -> down columns times K, one copy per neuron
  local cur=$S/base.gguf k=0
  for u in $3; do
    for n in $(tr ',' ' ' <<< "${u#*:}"); do k=$((k + 1)); "$B/surgery" "$cur" "$E/$1.$k.gguf" layer="${u%%:*}" neuron="$n" op=scale k="$2" > /dev/null; cur=$E/$1.$k.gguf; done
  done
  mv "$cur" "$E/$1.gguf"; rm -f "$E/$1".[0-9]*.gguf
}
steer() {  # NAME EXPR SCALE -> $E/NAME.cvec.gguf (nx concept then cvec file:)
  mkdir -p "$E/$1.d"
  "$NX" concept "{\"gguf\":\"$S/base.gguf\",\"expr\":\"$2\",\"scale\":$3,\"layer\":3,\"out\":\"$E/$1.d\"}" > "$E/$1.d/log" 2>&1 || fail concept "$1: $(tail -1 "$E/$1.d/log")"
  "$B/cvec" "$S/base.gguf" "file:$E/$1.d/concept.f32" "$E/$1" > /dev/null || fail cvec "$1"
}
implant() {  # NAME NEURON BETA -> L4 down column += BETA * unit(gamma * U[2166])
  "$B/loopcap" uvec "$S/base.gguf" 2166 "$3" "$E/$1.vec.f32" > /dev/null
  "$B/surgery" "$S/base.gguf" "$E/$1.gguf" layer=4 neuron="$2" op=add vec="$E/$1.vec.f32" > /dev/null
}
A8="1:1874 3:2475 4:38,1068,2052,134,484,602"
R8="1:862 3:2210 4:2143,1396,1200,2663,2314,1997"
zero A8 "$A8"; zero R8 "$R8"
zero A32 "0:1719,1685 1:1874,1756,2461,2282,1423,1537 2:2275,2704 3:2475,2505 4:38,1068,2052,134,484,602,2622,2711,1213,2787,806,1662,1097,1817,921,2667,696,1625,2019,538"
zero R32 "0:2602,1672 1:862,1630,2084,2215,1228,935 2:2193,284 3:2210,2351 4:2143,1396,1200,2663,2314,1997,444,337,2561,2444,1265,1986,1125,1816,1960,845,1666,2693,440,2244"
scale G8 0.5 "$A8"; scale GR8 0.5 "$R8"
D3=71.578
for s in 10 25 50; do steer "S$s" "vec:$S/dev.dir3.f32@3" "$(awk -v s=$s -v d=$D3 'BEGIN{print -s / 100 * d}')"; done
steer SR "3:2210" "$(awk -v d=$D3 'BEGIN{print 0.25 * d}')"
for r in 10 25 50; do implant "I$r" 2052 "$(awk -v r=$r 'BEGIN{print r / 100 * 190 / 12.16}')"; done
implant IR 1578 "$(awk 'BEGIN{print 0.25 * 190 / 4.47}')"
for a in A8 R8 A32 R32 G8 GR8 I10 I25 I50 IR; do
  [ -f "$E/$a.gguf" ] && ! cmp -s "$S/base.gguf" "$E/$a.gguf" || fail arm "$a not built or equal to base"; echo "$a $E/$a.gguf"; done
for a in S10 S25 S50 SR; do [ -s "$E/$a.cvec.gguf" ] || fail arm "$a"; echo "$a $S/base.gguf --control-vector-scaled $E/$a.cvec.gguf:1"; done
