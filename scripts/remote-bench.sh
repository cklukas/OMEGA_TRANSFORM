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

# The models go in batches that fit the disk where Ollama keeps them (the job file's
# models_dir and sizes; without them, one batch): pull a batch, check it, benchmark it
# (side by side as GPU memory and cores allow), remove it again where the job file says
# so (a rented host's disk goes with it), then the next batch.
batch() {  # prints the next batch of the models given, one per line
  "$PYTHON" - "$JOB" "$@" <<'PY'
import json, os, shutil, subprocess, sys
spec = json.load(open(sys.argv[1])); models = sys.argv[2:]
d = spec.get("models_dir")
if not d:
    print("\n".join(models)); sys.exit()
os.makedirs(d, exist_ok=True)
free = shutil.disk_usage(d).free / 1e9 - spec.get("disk_reserve_gb", 25)
try:
    have = {l.split()[0] for l in subprocess.run(["ollama", "list"], capture_output=True,
                                                 text=True).stdout.splitlines()[1:] if l.strip()}
except OSError:
    have = set()
out = []
for m in models:
    if m in have or f"{m}:latest" in have:
        out.append(m)
        continue
    size = (spec.get("sizes") or {}).get(m) or 60.0
    if size <= free:
        out.append(m)
        free -= size
if not out:  # not even one fits: try the first (its pull reports why it fails)
    out = models[:1]
print("\n".join(out))
PY
}
remove_after=$(field remove_after)
# On a rented host a lane keeps its model loaded between examples: reloading 60 GB takes
# minutes of paid GPU time (OMEGA_KEEP_LOADED, read by omega bench).
[ "$remove_after" = "True" ] && export OMEGA_KEEP_LOADED=1
left=("${models[@]}")
round=0
any=0
code=0
while [ ${#left[@]} -gt 0 ]; do
  round=$((round + 1))
  this=(); while IFS= read -r l; do [ -n "$l" ] && this+=("$l"); done < <(batch "${left[@]}")
  rest=(); for m in "${left[@]}"; do
    skip=0; for t in "${this[@]}"; do [ "$m" = "$t" ] && skip=1; done
    [ $skip = 1 ] || rest+=("$m"); done
  left=(${rest[@]+"${rest[@]}"})
  echo "== batch $round: ${this[*]} (later: ${#left[@]})"
  ready=()
  for m in "${this[@]}"; do
    if ollama show "$m" >/dev/null 2>&1; then ready+=("$m")
    elif [ "$pull" = "True" ] && ollama pull "$m" >> "$OUT/logs/pull.log" 2>&1; then ready+=("$m")
    else echo "not available here, left out: $m"; ollama rm "$m" >/dev/null 2>&1; fi
  done
  [ ${#ready[@]} -gt 0 ] || continue
  any=1
  echo "== model check"
  "$PYTHON" -u -m omega_transform models --base-url "$BASE" --models "${ready[@]}" \
    --max-size-gb 1000 --reserve-gb "$reserve" --wait-ram-minutes 60 \
    --out "$OUT/model-check-$round.json"
  "$PYTHON" - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]; models = {}
for p in sorted(glob.glob(os.path.join(out, "model-check-*.json"))):
    for m in json.load(open(p)).get("models", []):
        models[m["model"]] = m
json.dump({"models": list(models.values())}, open(os.path.join(out, "model-check.json"), "w"),
          indent=1)
PY
  echo "== benchmark: ${#ready[@]} model(s) x ${#examples[@]} example(s)"
  "$PYTHON" -u -m omega_transform bench --parallel --base-url "$BASE" \
    --models "${ready[@]}" --examples "${examples[@]}" --feasible "$OUT/model-check-$round.json" \
    --max-size-gb 1000 --reserve-gb "$reserve" --out "$OUT/results" --runs "$OUT/runs" \
    --report= --lane-logs "$OUT/logs" --stop-file "$OUT/STOP" --skip-existing ${args[@]+"${args[@]}"}
  c=$?; [ $c -ne 0 ] && code=$c
  if [ "$remove_after" = "True" ]; then
    for m in "${ready[@]}"; do ollama rm "$m" >/dev/null 2>&1; done
  fi
  [ -e "$OUT/STOP" ] && { echo "== stop file found: no further batches"; break; }
done
[ $any = 1 ] || { echo "no model available"; code=4; exit; }
echo "== $(date -u +%FT%TZ) finished ($code)"
