"""NetSathi v2.0 restore: verify manifest hashes, then restore DB + audit.

NetSathi v2.0 — Develop and design: Shiboshree Roy

Usage:
  python deploy/restore.py backups/netsathi-backup-YYYYMMDD-HHMMSS.tar.gz
                           [--db agent/incidents.db] [--audit agent/audit.jsonl]
                           [--force]
Safety: hashes in manifest.json must match or nothing is restored; existing
DB/audit are first copied aside as *.pre-restore-<timestamp>; overwriting a
non-empty existing DB requires --force. Stop the agent/dashboard first.
Also importable: restore_backup(archive, db, audit, force) -> dict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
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


def restore_backup(archive: str, db_path: str, audit_path: str | None,
                   force: bool = False) -> dict:
    if not os.path.isfile(archive):
        raise FileNotFoundError(f"backup archive not found: {archive}")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive, "r:gz") as tar:
            names = tar.getnames()
            # Refuse path traversal in a hand-crafted archive.
            for name in names:
                if name.startswith(("/", "..")) or "/../" in name:
                    raise ValueError(f"unsafe path in archive: {name!r}")
            tar.extractall(tmp, filter="data")  # names validated above
        manifest_path = os.path.join(tmp, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise ValueError("archive has no manifest.json; refusing restore")
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
        for name, info in (manifest.get("files") or {}).items():
            member = os.path.join(tmp, name)
            if not os.path.isfile(member):
                raise ValueError(f"manifest lists {name} but it is missing "
                                 "from the archive")
            if _sha256(member) != info.get("sha256"):
                raise ValueError(f"SHA-256 mismatch for {name}; archive is "
                                 "corrupt or tampered, refusing restore")
        plan = []
        if os.path.isfile(os.path.join(tmp, "incidents.db")):
            plan.append((os.path.join(tmp, "incidents.db"), db_path))
        if audit_path and os.path.isfile(os.path.join(tmp, "audit.jsonl")):
            plan.append((os.path.join(tmp, "audit.jsonl"), audit_path))
        if not plan:
            raise ValueError("archive contains neither incidents.db nor "
                             "audit.jsonl")
        for _src, dest in plan:
            if os.path.isfile(dest) and os.path.getsize(dest) > 0 \
                    and not force:
                raise FileExistsError(
                    f"{dest} already exists and is non-empty; stop "
                    "NetSathi and re-run with --force to overwrite "
                    "(current files are copied aside first)")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        restored, aside = [], []
        for src, dest in plan:
            os.makedirs(os.path.dirname(os.path.abspath(dest)),
                        exist_ok=True)
            if os.path.isfile(dest):
                backup_aside = f"{dest}.pre-restore-{stamp}"
                shutil.copy2(dest, backup_aside)
                aside.append(backup_aside)
                # Stale WAL/SHM must not be replayed over the restored DB.
                for suffix in ("-wal", "-shm"):
                    if os.path.isfile(dest + suffix):
                        os.remove(dest + suffix)
            shutil.copy2(src, dest)
            restored.append(dest)
        return {"restored": restored, "copied_aside": aside,
                "manifest": manifest}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Restore a NetSathi backup")
    parser.add_argument("archive")
    parser.add_argument("--db", default=os.environ.get(
        "NETSATHI_STORE_PATH") or os.environ.get("NETSATHI_DB")
        or os.path.join(_ROOT, "agent", "incidents.db"))
    parser.add_argument("--audit", default=os.environ.get(
        "NETSATHI_AUDIT_PATH") or os.environ.get("NETSATHI_AUDIT")
        or os.path.join(_ROOT, "agent", "audit.jsonl"))
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing non-empty DB/audit")
    args = parser.parse_args(argv)
    try:
        result = restore_backup(args.archive, args.db, args.audit,
                                force=args.force)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"restore refused: {exc}", file=sys.stderr)
        return 2
    for path in result["copied_aside"]:
        print(f"previous file copied aside: {path}")
    for path in result["restored"]:
        print(f"restored: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
