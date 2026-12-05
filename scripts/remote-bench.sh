#!/usr/bin/env bash
# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
#
# One benchmark job on a Linux or macOS host (this machine included), started by
# the grid dispatcher (omega_transform.grid, `omega grid run`) in the host's copy
# of the code. The job file (JSON) names the models, the examples and further
# `omega bench` options. Steps:
#   1. check the sandbox (candidate programs never run outside it)
#   2. pull the models that are not installed, if the host may pull
#   3. model check -> $OUT/model-check.json (memory and speed on this host)
#   4. `omega bench --parallel`: as many models at once as this machine's memory
#      and cores hold (read here, at the start; nothing is assumed)
#   5. write $OUT/DONE with the exit code
# $OUT/PID holds this script's process id while it runs; $OUT/STOP (written by
# the dispatcher) lets the running runs finish and starts no new ones.
# Works with bash 3.2 (macOS).
#
# Usage: scripts/remote-bench.sh --job FILE
# Environment: OMEGA_REMOTE_OUT (output folder), OMEGA_HOST_LABEL, PYTHON.
set -uo pipefail
cd "$(dirname "$0")/.."
[ "${1:-}" = "--job" ] && [ -n "${2:-}" ] || { echo "usage: $0 --job FILE"; exit 2; }
JOB="$2"
OUT="${OMEGA_REMOTE_OUT:?set OMEGA_REMOTE_OUT}"
PYTHON="${PYTHON:-python3}"
BASE="http://127.0.0.1:11434"
mkdir -p "$OUT/results" "$OUT/runs" "$OUT/logs"
echo $$ > "$OUT/PID"
code=1
trap 'echo "$code" > "$OUT/DONE"; rm -f "$OUT/PID"' EXIT

field() { "$PYTHON" -c 'import json,sys; v=json.load(open(sys.argv[1]))[sys.argv[2]]
print("\n".join(v) if isinstance(v, list) else v)' "$JOB" "$1"; }
models=(); while IFS= read -r l; do [ -n "$l" ] && models+=("$l"); done < <(field models)
examples=(); while IFS= read -r l; do [ -n "$l" ] && examples+=("$l"); done < <(field examples)
args=(); while IFS= read -r l; do [ -n "$l" ] && args+=("$l"); done < <(field args)
pull=$(field pull)
reserve=$(field reserve_gb)

echo "== $(date -u +%FT%TZ) code $(cat COMMIT 2>/dev/null), ${OMEGA_HOST_LABEL:-unknown host}"
echo "== ${#models[@]} model(s): ${models[*]}"
"$PYTHON" -m omega_transform sandbox || { echo "no sandbox on this host: not running"; code=3; exit; }

ready=()
for m in "${models[@]}"; do
  if ollama show "$m" >/dev/null 2>&1; then ready+=("$m")
  elif [ "$pull" = "True" ] && ollama pull "$m" >> "$OUT/logs/pull.log" 2>&1; then ready+=("$m")
  else echo "not available here, left out: $m"; fi
done
[ ${#ready[@]} -gt 0 ] || { echo "no model available"; code=4; exit; }

echo "== model check"
"$PYTHON" -m omega_transform models --base-url "$BASE" --models "${ready[@]}" \
  --max-size-gb 1000 --reserve-gb "$reserve" --wait-ram-minutes 60 --out "$OUT/model-check.json"

echo "== benchmark: ${#ready[@]} model(s) x ${#examples[@]} example(s)"
"$PYTHON" -m omega_transform bench --parallel --base-url "$BASE" \
  --models "${ready[@]}" --examples "${examples[@]}" --feasible "$OUT/model-check.json" \
  --max-size-gb 1000 --reserve-gb "$reserve" --out "$OUT/results" --runs "$OUT/runs" \
  --report "" --lane-logs "$OUT/logs" --stop-file "$OUT/STOP" --skip-existing ${args[@]+"${args[@]}"}
code=$?
echo "== $(date -u +%FT%TZ) finished ($code)"
