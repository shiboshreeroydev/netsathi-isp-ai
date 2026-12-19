#!/bin/sh
# NetSathi v2.0 — Develop and design: Shiboshree Roy
# Daily backup example (cron): 15 3 * * * /opt/netsathi/deploy/backup.sh
set -eu
cd "$(dirname "$0")/.."
exec python3 deploy/backup.py "$@"
