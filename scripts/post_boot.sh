#!/usr/bin/env bash
# Started in the background by launch_tp2.sh. After the server is healthy:
#   1. on both nodes: drop leftover checkpoint page cache, read the PLE table in (tools/ple/ple_prewarm.py)
#   2. boot sanity: three known-answer prompts (tools/bench/boot_sanity.py); marker file on failure
# Reads only. Logs to $LOG_DIR/post_boot.log.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
# shellcheck source=/dev/null
source "$HERE/config.env"
LOG="$LOG_DIR/post_boot.log"
PLE_GLOB=${PLE_GLOB:-'~/.cache/sglang/ple/*/ple_table_*.bin'}
log() { echo "$(date "+%F %T") $*" >> "$LOG"; }

log "waiting for health"
for _ in $(seq 1 180); do curl -s -m 3 "localhost:$API_PORT/health" >/dev/null 2>&1 && break; sleep 10; done
log "healthy; prewarming the PLE table on both nodes"
PY="nice -n 10 python3 -I $REPO/tools/ple/ple_prewarm.py $MODEL_PATH '$PLE_GLOB'"
eval "$PY" >> "$LOG" 2>&1 &
ssh -o BatchMode=yes "$WORKER_HOST" "$PY" >> "$LOG" 2>&1 &
wait
log "prewarm finished"

BASE_URL="http://127.0.0.1:$API_PORT" MODEL="$SERVED_NAME" MARKER="$LOG_DIR/BOOT_SANITY_FAILED" \
  "$PYTHON_BIN" -I "$REPO/tools/bench/boot_sanity.py" boot >> "$LOG" 2>&1
