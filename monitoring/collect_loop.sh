#!/usr/bin/env bash
# Regular API data collection loop for Docker.
# Default: every 24 hours. Override with COLLECT_INTERVAL_SECONDS.
set -euo pipefail

INTERVAL="${COLLECT_INTERVAL_SECONDS:-86400}"
echo "Starting regular API collection every ${INTERVAL}s"

while true; do
  echo "[$(date -Iseconds)] Running weather/air-quality + automated URTI bulletin sync"
  python3 -m src.pipeline.run_local_pipeline --stage collect || echo "Collect failed; will retry next cycle"
  echo "[$(date -Iseconds)] Sleeping ${INTERVAL}s"
  sleep "${INTERVAL}"
done
