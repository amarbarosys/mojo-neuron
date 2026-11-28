#!/usr/bin/env bash
# surg-screen.sh ARMS.txt [QSET]: surg-eval every arm line `NAME MODEL [llama-server args]` in order (one GPU job for all,
# run it under `gpu-wait run --shared --vram 3`). M0 decode arms: a line `NAME base.gguf -` with CHAT_EXTRA_<NAME> set.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); Q=${2:-dev}
while read -r name model args; do
  [ -n "$name" ] || continue
  ce=CHAT_EXTRA_$name; x=${!ce:-}; [ -n "$x" ] || x='{}'; [ "$args" = "-" ] && args=""
  SURG_ARGS="$args" CHAT_EXTRA="$x" "$H/surg-eval.sh" "$name" "$model" "$Q" < /dev/null || echo "FAIL arm $name"
done < "${1:?ARMS.txt}"
