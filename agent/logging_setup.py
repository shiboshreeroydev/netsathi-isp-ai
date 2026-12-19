"""Structured logging for NetSathi v2.0 (text or JSON lines, with rotation).

NetSathi v2.0 — Develop and design: Shiboshree Roy

setup_logging() is idempotent: calling it again replaces the handlers it
installed before (tagged `_netsathi_handler`) instead of stacking duplicates.
JSON format emits one object per line: ts, level, logger, msg, plus any
`extra={...}` fields and exception text — ready for journald/Loki/filebeat.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

__all__ = ["setup_logging", "get_logger", "JsonFormatter"]

_STANDARD_ATTRS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "taskName",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(
                record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                try:
                    json.dumps(value)
                    entry[key] = value
                except (TypeError, ValueError):
                    entry[key] = repr(value)
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(level: str = "INFO", log_format: str = "text",
                  log_path: str | None = None,
                  max_bytes: int = 5_000_000, backup_count: int = 5,
                  logger_name: str = "netsathi") -> logging.Logger:
    """Configure the `netsathi` logger: console + optional rotating file."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_netsathi_handler", False):
            logger.removeHandler(handler)
            handler.close()

    if str(log_format).lower() == "json":
        formatter: logging.Formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    console._netsathi_handler = True  # type: ignore[attr-defined]
    logger.addHandler(console)

    if log_path:
        directory = os.path.dirname(os.path.abspath(log_path))
        os.makedirs(directory, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path, maxBytes=int(max_bytes),
            backupCount=int(backup_count), encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler._netsathi_handler = True  # type: ignore[attr-defined]
        logger.addHandler(file_handler)
    return logger


def get_logger(name: str = "netsathi") -> logging.Logger:
    return logging.getLogger(name)
