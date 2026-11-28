#!/usr/bin/env bash
# docs/prereg-metis-implants.md: run tools/implants-harness.py stage metis on Metis through spark. UPTO=build stops before the eval jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
MB=$HOME/Projects/mojo/mojo-baro; T=${BARO_TREE:-$MB}
export ENGINE=${ENGINE:-$T/.work/spimp/spark-arm} PACK=${PACK:-$MB/.work/spark-metis/pack} GGUF=${GGUF:-$MB/.work/proto2/metis-63m-proto2.gguf}
export TOKENIZER=${TOKENIZER:-$MB/.work/spark-metis/pack/tokenizer.json} BUILDER=${BUILDER:-$PWD/.work/implants} VRAM_GB=${VRAM_GB:-3} MEM_GB=${MEM_GB:-6}
[ -x "$ENGINE" ] && [ -x "$BUILDER" ] || { echo "FAIL setup: ENGINE $ENGINE or BUILDER $BUILDER missing"; exit 1; }
sha256sum "$ENGINE" "$BUILDER" "$GGUF" | cut -c1-16
exec "${PY:-$MB/.venv/bin/python}" -I tools/implants-harness.py "${W:-$PWD/.work/metis-implants}" metis
