#!/usr/bin/env bash
# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
#
# The benchmark on a remote GPU host, started there by `omega host start NAME -- ...`
# (omega_transform/hosts.py) from the copied code. Steps:
#   1. check the sandbox (candidate programs never run outside it)
#   2. pull the models into the host's Ollama
#   3. model check -> $OUT/model-check.json (measures each model's memory)
#   4. `omega bench --parallel`: as many models at once as this machine's GPU memory
#      and CPU cores hold (read here, at the start; nothing is assumed)
#   5. touch $OUT/DONE
#
# Usage: scripts/remote-bench.sh --models M [M ...] [omega bench options]
# Environment:
#   OMEGA_REMOTE_OUT  output folder (results/, runs/, logs; default /content/omega/out)
#   ANSWERS, PATIENCE budget in model answers and patience per run (default 100, 15)
#   EXAMPLES          example directories (default: every example except toy)
#   LANES             cap on parallel lanes (default: only memory and cores limit)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OMEGA_REMOTE_OUT:-/content/omega/out}"
ANSWERS="${ANSWERS:-100}"
PATIENCE="${PATIENCE:-15}"
PYTHON="${PYTHON:-python3}"
BASE="http://127.0.0.1:11434"
mkdir -p "$OUT/results" "$OUT/runs" "$OUT/logs"
trap 'touch "$OUT/DONE"' EXIT

models=()
rest=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--models" ]; then
    shift
    while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do models+=("$1"); shift; done
  else
    rest+=("$1"); shift
  fi
done
[ ${#models[@]} -gt 0 ] || { echo "usage: $0 --models M [M ...] [omega bench options]"; exit 2; }
if [ -n "${EXAMPLES:-}" ]; then
  read -r -a examples <<< "$EXAMPLES"
else
  examples=()
  for d in examples/*/; do
    [ "$d" = "examples/toy/" ] || [ ! -f "$d/omega.toml" ] || examples+=("${d%/}")
  done
fi

echo "== $(date -u +%FT%TZ) code $(cat COMMIT 2>/dev/null), ${OMEGA_HOST_LABEL:-unknown host}"
echo "== $(nproc) cores, $(free -g | awk '/Mem:/{print $2}') GB RAM"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
"$PYTHON" -m omega_transform sandbox || { echo "no sandbox on this host: not running"; exit 3; }

echo "== pulling ${#models[@]} model(s)"
pulled=()
for m in "${models[@]}"; do
  if ollama pull "$m" >> "$OUT/logs/pull.log" 2>&1; then pulled+=("$m")
  else echo "pull failed, left out: $m (see logs/pull.log)"; fi
done
[ ${#pulled[@]} -gt 0 ] || { echo "no model could be pulled"; exit 4; }
models=("${pulled[@]}")

echo "== model check"
"$PYTHON" -m omega_transform models --base-url "$BASE" --models "${models[@]}" \
  --max-size-gb 1000 --out "$OUT/model-check.json"

echo "== benchmark: ${#models[@]} model(s) x ${#examples[@]} example(s), at most $ANSWERS answers each"
"$PYTHON" -m omega_transform bench --parallel ${LANES:-} --base-url "$BASE" \
  --models "${models[@]}" --examples "${examples[@]}" --feasible "$OUT/model-check.json" \
  --max-size-gb 1000 --answers "$ANSWERS" --patience "$PATIENCE" \
  --out "$OUT/results" --runs "$OUT/runs" --report "" --lane-logs "$OUT/logs" \
  --stop-file "$OUT/STOP" --skip-existing "${rest[@]}"
echo "== $(date -u +%FT%TZ) finished"
