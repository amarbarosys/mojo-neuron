#!/usr/bin/env bash
# keystudy-check.sh: parity gate of docs/prereg-implant-keys.md (CPU only). Builds src/causal/keystudy, extracts its
# inputs, then requires (1) CPU x = spark capture (cos >= 0.999 on the 64 rows), (2) spark's own implant file replayed on
# CPU reproduces the spark verdict (exact 6 +-1, para 0, changed 15 +-3, off agreement >= 99%), (3) a mutant (keys one
# position early) drops exact to <= 2. Exit 0 only on "VERDICT PASS".
set -euo pipefail
cd "$(dirname "$0")/.."
M=${MOJO:-$HOME/Projects/mojo/mojo-libs/libs/gguf/.venv/bin/mojo}; GG=${GGUF_SRC:-$HOME/Projects/mojo/mojo-libs/libs/gguf/src}; JS=${JSON_SRC:-$HOME/Projects/mojo/mojo-libs/libs/json/src}
G=${GGUF:-$HOME/Projects/mojo/mojo-baro/.work/proto2/metis-63m-proto2.gguf}; W=.work/metis-implants; O=.work/keystudy
cap() { systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -- timeout 900 "$@"; }
scripts/keystudy-data.sh "$W" "$O"
rm -f "$O/keystudy"
cap "$M" build src/causal/keystudy.mojo -I src -I "$GG" -I "$JS" -o "$O/keystudy" > "$O/build.log" 2>&1 || { echo "FAIL build: $(grep -m1 error "$O/build.log")"; exit 1; }
cap "$O/keystudy" "$G" "$O" parity "$W/cap-metis" "$W/imp-metis.bin" > "$O/parity.log" 2>&1 || true
cat "$O/parity.log"
grep -q '^VERDICT PASS' "$O/parity.log" || { echo "FAIL keystudy-check: see $O/parity.log"; exit 1; }
