"""NetSathi v2.0 backup: incident DB (SQLite online backup) + audit log.

NetSathi v2.0 — Develop and design: Shiboshree Roy

Usage:
  python deploy/backup.py [--db agent/incidents.db] [--audit agent/audit.jsonl]
                          [--out backups/] [--keep 14]
Creates backups/netsathi-backup-YYYYMMDD-HHMMSS.tar.gz containing
incidents.db, audit.jsonl (if present) and manifest.json with SHA-256
hashes (restore.py verifies them before touching anything).
Also importable: create_backup(db, audit, out_dir) -> archive path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tarfile
import tempfile
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_backup(db_path: str, audit_path: str | None,
                  out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    archive = os.path.join(out_dir, f"netsathi-backup-{stamp}.tar.gz")
    manifest = {"app": "NetSathi", "version": "2.0.0",
                "identity": "NetSathi v2.0 — Develop and design: "
                            "Shiboshree Roy",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "files": {}}
    with tempfile.TemporaryDirectory() as tmp:
        members = []
        if db_path and os.path.isfile(db_path):
            dest = os.path.join(tmp, "incidents.db")
            # Online backup API: consistent even while the agent writes.
            with sqlite3.connect(db_path) as src, \
                    sqlite3.connect(dest) as dst:
                src.backup(dst)
            members.append(dest)
        if audit_path and os.path.isfile(audit_path):
            dest = os.path.join(tmp, "audit.jsonl")
            with open(audit_path, "rb") as src, open(dest, "wb") as dst:
                dst.write(src.read())
            members.append(dest)
        for member in members:
            manifest["files"][os.path.basename(member)] = {
                "sha256": _sha256(member), "bytes": os.path.getsize(member)}
        manifest_path = os.path.join(tmp, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        with tarfile.open(archive, "w:gz") as tar:
            for member in members + [manifest_path]:
                tar.add(member, arcname=os.path.basename(member))
    return archive


def prune(out_dir: str, keep: int) -> list[str]:
    if keep <= 0 or not os.path.isdir(out_dir):
        return []
    archives = sorted(
        (os.path.join(out_dir, n) for n in os.listdir(out_dir)
         if n.startswith("netsathi-backup-") and n.endswith(".tar.gz")),
        reverse=True)
    removed = []
    for old in archives[keep:]:
        os.remove(old)
        removed.append(old)
    return removed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Back up NetSathi DB + audit")
    parser.add_argument("--db", default=os.environ.get(
        "NETSATHI_STORE_PATH") or os.environ.get("NETSATHI_DB")
        or os.path.join(_ROOT, "agent", "incidents.db"))
    parser.add_argument("--audit", default=os.environ.get(
        "NETSATHI_AUDIT_PATH") or os.environ.get("NETSATHI_AUDIT")
        or os.path.join(_ROOT, "agent", "audit.jsonl"))
    parser.add_argument("--out", default=os.path.join(_ROOT, "backups"))
    parser.add_argument("--keep", type=int, default=14,
                        help="keep newest N archives (0 = keep all)")
    args = parser.parse_args(argv)
    archive = create_backup(args.db, args.audit, args.out)
    removed = prune(args.out, args.keep)
    print(f"backup written: {archive} ({os.path.getsize(archive)} bytes)")
    for old in removed:
        print(f"pruned old backup: {old}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
