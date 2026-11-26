#!/usr/bin/env bash
# Run by ple-guard.timer on rank 0: check both nodes' PLE tables, re-read any below 97%.
# Skipped while the server is down or still starting. Edit the three paths for your boxes.
REPO=${REPO:-$HOME/Balanced-SGLang-Qwen3.8-Flash-Next-NVFP4-Dual-DGX-Spark}
WORKER_HOST=${WORKER_HOST:-spark2}
LOG=${LOG:-$HOME/qwen-logs/ple_guard.log}
PY="nice -n 10 python3 -I $REPO/ops/ple-guard/ple_guard.py 97"
curl -s -m 3 localhost:8000/health >/dev/null 2>&1 || { echo "$(date "+%F %T") server not healthy; skipped" >> "$LOG"; exit 0; }
{ $PY; ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_HOST" "$PY"; } 2>&1 | sed "s/^/$(date "+%F %T") /" >> "$LOG"
