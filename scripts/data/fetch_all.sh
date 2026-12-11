#!/usr/bin/env bash
# Fetch everything in the manifest; retries until all complete. Safe to re-run any time.
export HF_HUB_DISABLE_XET=1   # Xet storage is unreachable through the cluster proxy
cd "$(dirname "$0")/../.."
for i in $(seq 1 50); do
  python scripts/data/fetch.py --workers "${WORKERS:-64}" "$@" && { echo "ALL DONE"; exit 0; }
  echo "attempt $i failed; retrying in 60s"; sleep 60
done
