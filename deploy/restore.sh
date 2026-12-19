#!/bin/sh
# NetSathi v2.0 — Develop and design: Shiboshree Roy
# Usage: deploy/restore.sh backups/netsathi-backup-....tar.gz --force
# Stop the agent/dashboard first.
set -eu
cd "$(dirname "$0")/.."
exec python3 deploy/restore.py "$@"
