#!/usr/bin/env bash
# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
#
# Dead-man's switch for a rented Colab runtime (started by omega_transform.hosts when it
# prepares the runtime). The grid's dispatcher touches ROOT/HEARTBEAT on every pass; when
# that has not happened for ORPHAN_MINUTES (the dispatcher ended, the Mac sleeps or lost
# its network), the runtime would go on costing with nobody to stop it. Then this script
# lets the running jobs start no new runs (STOP), and releases the runtime itself through
# Colab's runtime-management service, the call google.colab.runtime.unassign() makes:
# POST http://$TBE_RUNTIME_ADDR/unassign. No user credentials are needed for that.
#
# Usage: colab-watchdog.sh ROOT ORPHAN_MINUTES
# Environment (tests): OMEGA_UNASSIGN_URL overrides the service, OMEGA_WATCHDOG_INTERVAL
# the seconds between checks (default 60).
set -u
ROOT="${1:?usage: $0 ROOT ORPHAN_MINUTES}"
LIMIT_S=$(( ${2:?usage: $0 ROOT ORPHAN_MINUTES} * 60 ))
INTERVAL="${OMEGA_WATCHDOG_INTERVAL:-60}"
HB="$ROOT/HEARTBEAT"
LOG="$ROOT/watchdog.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

echo $$ > "$ROOT/watchdog.pid"
[ -e "$HB" ] || touch "$HB"
log "watching $HB: release the runtime after $(( LIMIT_S / 60 )) min without the dispatcher"

unassign_url() {
  if [ -n "${OMEGA_UNASSIGN_URL:-}" ]; then echo "$OMEGA_UNASSIGN_URL"; return; fi
  local addr
  addr=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^TBE_RUNTIME_ADDR=//p')
  if [ -z "$addr" ]; then  # Colab's own processes carry it too
    for p in $(pgrep -f "jupyter|kernel_manager|colab" 2>/dev/null); do
      addr=$(tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | sed -n 's/^TBE_RUNTIME_ADDR=//p')
      [ -n "$addr" ] && break
    done
  fi
  [ -n "$addr" ] && echo "http://$addr/unassign"
}

stopped=0
while true; do
  sleep "$INTERVAL"
  now=$(date +%s)
  beat=$(stat -c %Y "$HB" 2>/dev/null || stat -f %m "$HB" 2>/dev/null || echo "$now")
  age=$(( now - beat ))
  [ "$age" -lt "$LIMIT_S" ] && { stopped=0; continue; }
  if [ "$stopped" = 0 ]; then
    log "no word from the dispatcher for $(( age / 60 )) min: no new runs, releasing the runtime"
    for d in "$ROOT"/out/*/; do [ -d "$d" ] && [ ! -e "$d/DONE" ] && touch "$d/STOP"; done
    stopped=1
  fi
  url=$(unassign_url)
  if [ -z "$url" ]; then
    log "cannot find Colab's runtime-management service (TBE_RUNTIME_ADDR); trying again"
    continue
  fi
  code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$url" || echo "000")
  log "POST $url -> HTTP $code"
  [ "$code" = "200" ] && { log "runtime released"; exit 0; }
done
