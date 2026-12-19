"""NetSathi v2.0 configuration: schema validation + JSON/env loading.

NetSathi v2.0 — Develop and design: Shiboshree Roy

Rules:
- Every field is type/range/enum checked; ALL problems are collected and
  reported together in one ConfigError with specific, actionable messages
  (never a bare KeyError/TypeError from deep inside the agent).
- Secrets come from the environment, not the JSON file:
  NETSATHI_DASHBOARD_PASSWORD, NETSATHI_SECRET_KEY,
  NETSATHI_MIKROTIK_PASSWORD, NETSATHI_SSH_PASSWORD.
  Env values override whatever (if anything) is in the file.
- Unknown top-level keys are an error (typos like "mod" for "mode" must not
  silently fall back to defaults). Keys starting with "_" are treated as
  comments and ignored. The internal callables "approval_callback" and
  "runner" may be injected programmatically (never from JSON).
"""

from __future__ import annotations

import copy
import json
import os
import re

__all__ = ["ConfigError", "validate_config", "load_config", "redact_config",
           "MODES", "TARGET_TYPES", "INFERENCE_BACKENDS", "DEFAULTS"]

MODES = ("dry-run", "approval", "auto")
TARGET_TYPES = ("ping", "tcp", "http", "dns")
INFERENCE_BACKENDS = ("auto", "pytorch", "gguf", "rules")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
LOG_FORMATS = ("text", "json")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS: dict = {
    "mode": "dry-run",
    "interval": 60,
    "targets": [],
    "store_path": "agent/incidents.db",
    "audit_path": "agent/audit.jsonl",
    "checkpoint_dir": None,
    "gguf_path": None,
    "inference_backend": "auto",
    "dashboard_host": "127.0.0.1",
    "dashboard_port": 8787,
    "dashboard_password": None,
    "secret_key": None,
    "log_level": "INFO",
    "log_format": "text",
    "log_path": None,
    "log_max_bytes": 5_000_000,
    "log_backup_count": 5,
    "retry": {"max_attempts": 3, "base_delay": 1.0, "max_delay": 30.0},
    "mikrotik": {"host": None, "username": None, "password": None,
                 "port": 8728, "timeout": 10.0},
    "ssh": {"host": None, "username": None, "password": None,
            "port": 22, "key_filename": None, "timeout": 10.0},
}

# Aliases accepted on input, normalised to the canonical key.
_ALIASES = {"db_path": "store_path", "checkpoint": "checkpoint_dir",
            "gguf": "gguf_path", "backend": "inference_backend"}
_INTERNAL_KEYS = {"approval_callback", "runner"}


class ConfigError(ValueError):
    """Config is invalid; str(exc) lists every problem found."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _type_name(v) -> str:
    return {bool: "boolean", int: "integer", float: "number", str: "string",
            list: "list", dict: "object", type(None): "null"}.get(
                type(v), type(v).__name__)


class _Checker:
    def __init__(self):
        self.errors: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def enum(self, cfg, key, allowed, where="config"):
        v = cfg.get(key)
        if v not in allowed:
            self.err(f"{where}.{key} must be one of {list(allowed)}, "
                     f"got {v!r}")
            return False
        return True

    def number(self, cfg, key, lo, hi, where="config", integer=False):
        v = cfg.get(key)
        if integer and (not isinstance(v, int) or isinstance(v, bool)):
            self.err(f"{where}.{key} must be an integer between {lo} and "
                     f"{hi}, got {v!r} ({_type_name(v)})")
            return False
        if not _is_number(v):
            self.err(f"{where}.{key} must be a number between {lo} and {hi}, "
                     f"got {v!r} ({_type_name(v)})")
            return False
        if not (lo <= v <= hi):
            self.err(f"{where}.{key}={v} is out of range; "
                     f"must be between {lo} and {hi}")
            return False
        return True

    def string(self, cfg, key, where="config", allow_none=False,
               non_empty=True):
        v = cfg.get(key)
        if v is None and allow_none:
            return True
        if not isinstance(v, str):
            self.err(f"{where}.{key} must be a string"
                     f"{' or null' if allow_none else ''}, "
                     f"got {v!r} ({_type_name(v)})")
            return False
        if non_empty and not v.strip():
            self.err(f"{where}.{key} must not be empty")
            return False
        return True


def _validate_target(chk: _Checker, idx: int, target) -> None:
    where = f"config.targets[{idx}]"
    if not isinstance(target, dict):
        chk.err(f"{where} must be an object like "
                f'{{"name": "gateway", "type": "ping", "host": "192.168.1.1"}}, '
                f"got {target!r} ({_type_name(target)})")
        return
    allowed = {"name", "type", "host", "url", "port", "timeout", "fault_hint"}
    for key in target:
        if key not in allowed and not key.startswith("_"):
            chk.err(f"{where} has unknown key {key!r}; "
                    f"allowed keys: {sorted(allowed)}")
    if not isinstance(target.get("name"), str) or not target["name"].strip():
        chk.err(f"{where}.name is required and must be a non-empty string, "
                f"got {target.get('name')!r}")
    kind = target.get("type")
    if kind not in TARGET_TYPES:
        chk.err(f"{where}.type must be one of {list(TARGET_TYPES)}, "
                f"got {kind!r}")
        return
    if "timeout" in target:
        chk.number(target, "timeout", 0.1, 60, where=where)
    if kind in ("ping", "tcp", "dns"):
        if not isinstance(target.get("host"), str) \
                or not target["host"].strip():
            chk.err(f"{where}.host is required for type {kind!r} and must "
                    f"be a non-empty string, got {target.get('host')!r}")
    if kind == "tcp":
        if "port" not in target:
            chk.err(f"{where}.port is required for type 'tcp' "
                    f"(integer 1-65535)")
        else:
            chk.number(target, "port", 1, 65535, where=where, integer=True)
    if kind == "http":
        url = target.get("url") or target.get("host")
        if not isinstance(url, str) or not url.strip():
            chk.err(f"{where}.url is required for type 'http', "
                    f"got {target.get('url')!r}")
        elif not re.match(r"^https?://", url):
            chk.err(f"{where}.url must start with http:// or https://, "
                    f"got {url!r}")
    if "fault_hint" in target and not isinstance(target["fault_hint"], str):
        chk.err(f"{where}.fault_hint must be a string, "
                f"got {target['fault_hint']!r}")


def validate_config(data: dict | None) -> dict:
    """Validate + normalise a config dict. Returns a NEW dict with defaults
    filled in. Raises ConfigError listing every problem."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"config must be a JSON object, got {data!r} ({_type_name(data)})")
    chk = _Checker()
    cfg = copy.deepcopy(DEFAULTS)
    known = set(DEFAULTS) | set(_ALIASES) | _INTERNAL_KEYS
    for key, value in data.items():
        if key.startswith("_"):
            continue
        if key not in known:
            chk.err(f"config has unknown key {key!r}; "
                    f"allowed keys: {sorted(set(DEFAULTS) | set(_ALIASES))}")
            continue
        canonical = _ALIASES.get(key, key)
        if isinstance(cfg.get(canonical), dict) and isinstance(value, dict):
            merged = dict(cfg[canonical])
            for sub_key, sub_val in value.items():
                if sub_key.startswith("_"):
                    continue
                if sub_key not in merged:
                    chk.err(f"config.{canonical} has unknown key "
                            f"{sub_key!r}; allowed: {sorted(merged)}")
                else:
                    merged[sub_key] = sub_val
            cfg[canonical] = merged
        else:
            cfg[canonical] = value

    chk.enum(cfg, "mode", MODES)
    chk.number(cfg, "interval", 5, 86400)
    chk.enum(cfg, "inference_backend", INFERENCE_BACKENDS)
    chk.string(cfg, "store_path")
    chk.string(cfg, "audit_path")
    chk.string(cfg, "checkpoint_dir", allow_none=True)
    chk.string(cfg, "gguf_path", allow_none=True)
    chk.string(cfg, "dashboard_host")
    chk.number(cfg, "dashboard_port", 1, 65535, integer=True)
    chk.string(cfg, "dashboard_password", allow_none=True, non_empty=False)
    chk.string(cfg, "secret_key", allow_none=True, non_empty=False)
    chk.enum(cfg, "log_level", LOG_LEVELS)
    chk.enum(cfg, "log_format", LOG_FORMATS)
    chk.string(cfg, "log_path", allow_none=True)
    chk.number(cfg, "log_max_bytes", 10_000, 1_000_000_000, integer=True)
    chk.number(cfg, "log_backup_count", 0, 100, integer=True)

    if not isinstance(cfg["targets"], list):
        chk.err(f"config.targets must be a list of target objects, "
                f"got {cfg['targets']!r} ({_type_name(cfg['targets'])})")
    else:
        seen_names = set()
        for i, target in enumerate(cfg["targets"]):
            _validate_target(chk, i, target)
            if isinstance(target, dict) and isinstance(
                    target.get("name"), str):
                if target["name"] in seen_names:
                    chk.err(f"config.targets[{i}].name {target['name']!r} "
                            f"is duplicated; target names must be unique")
                seen_names.add(target["name"])

    retry = cfg["retry"]
    if not isinstance(retry, dict):
        chk.err(f"config.retry must be an object, got {retry!r}")
    else:
        chk.number(retry, "max_attempts", 1, 5, where="config.retry",
                   integer=True)
        chk.number(retry, "base_delay", 0, 30, where="config.retry")
        chk.number(retry, "max_delay", 0, 300, where="config.retry")
        if _is_number(retry.get("base_delay")) \
                and _is_number(retry.get("max_delay")) \
                and retry["max_delay"] < retry["base_delay"]:
            chk.err("config.retry.max_delay must be >= base_delay "
                    f"({retry['max_delay']} < {retry['base_delay']})")

    for section in ("mikrotik", "ssh"):
        sec = cfg[section]
        if not isinstance(sec, dict):
            chk.err(f"config.{section} must be an object, got {sec!r}")
            continue
        chk.string(sec, "host", where=f"config.{section}", allow_none=True)
        chk.string(sec, "username", where=f"config.{section}",
                   allow_none=True)
        chk.string(sec, "password", where=f"config.{section}",
                   allow_none=True, non_empty=False)
        chk.number(sec, "port", 1, 65535, where=f"config.{section}",
                   integer=True)
        chk.number(sec, "timeout", 0.1, 120, where=f"config.{section}")
        if sec.get("host") and not sec.get("username"):
            chk.err(f"config.{section}.username is required when "
                    f"config.{section}.host is set")
    if isinstance(cfg["ssh"], dict):
        chk.string(cfg["ssh"], "key_filename", where="config.ssh",
                   allow_none=True)

    for key in _INTERNAL_KEYS:
        if key in cfg and cfg[key] is not None and not callable(cfg[key]):
            chk.err(f"config.{key} must be callable (it can only be "
                    f"injected from Python code, not JSON)")

    if chk.errors:
        raise ConfigError(
            "invalid NetSathi config (%d problem%s):\n  - %s" % (
                len(chk.errors), "s" if len(chk.errors) != 1 else "",
                "\n  - ".join(chk.errors)))
    return cfg


# env var -> (config path, parser). Secrets first.
_ENV_MAP = {
    "NETSATHI_DASHBOARD_PASSWORD": (("dashboard_password",), str),
    "NETSATHI_SECRET_KEY": (("secret_key",), str),
    "NETSATHI_MIKROTIK_PASSWORD": (("mikrotik", "password"), str),
    "NETSATHI_SSH_PASSWORD": (("ssh", "password"), str),
    "NETSATHI_MODE": (("mode",), str),
    "NETSATHI_INTERVAL": (("interval",), float),
    "NETSATHI_STORE_PATH": (("store_path",), str),
    "NETSATHI_DB": (("store_path",), str),
    "NETSATHI_AUDIT_PATH": (("audit_path",), str),
    "NETSATHI_AUDIT": (("audit_path",), str),
    "NETSATHI_CHECKPOINT": (("checkpoint_dir",), str),
    "NETSATHI_CHECKPOINT_DIR": (("checkpoint_dir",), str),
    "NETSATHI_GGUF_PATH": (("gguf_path",), str),
    "NETSATHI_INFERENCE_BACKEND": (("inference_backend",), str),
    "NETSATHI_DASHBOARD_HOST": (("dashboard_host",), str),
    "NETSATHI_DASHBOARD_PORT": (("dashboard_port",), int),
    "PORT": (("dashboard_port",), int),
    "NETSATHI_LOG_LEVEL": (("log_level",), str),
    "NETSATHI_LOG_FORMAT": (("log_format",), str),
    "NETSATHI_LOG_PATH": (("log_path",), str),
}


def _apply_env(data: dict, env) -> dict:
    data = copy.deepcopy(data)
    for var, (path, parser) in _ENV_MAP.items():
        raw = env.get(var)
        if raw is None or raw == "":
            continue
        try:
            value = parser(raw)
        except (TypeError, ValueError):
            raise ConfigError(
                f"environment variable {var}={raw!r} is not a valid "
                f"{parser.__name__}") from None
        node = data
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(
                    f"config.{'.'.join(path[:-1])} must be an object to "
                    f"apply {var}")
        node[path[-1]] = value
    return data


def load_config(path: str | None = None, env=None) -> dict:
    """Load config JSON + env overrides, validated.

    Search order when path is None: $NETSATHI_CONFIG, agent/config.json,
    agent/config.example.json. An explicitly given path that does not exist
    is a hard error (no silent fallback to the example in production).
    """
    env = os.environ if env is None else env
    explicit = path or env.get("NETSATHI_CONFIG")
    data: dict = {}
    if explicit:
        if not os.path.isfile(explicit):
            raise ConfigError(f"config file not found: {explicit} "
                              f"(check the --config path / NETSATHI_CONFIG)")
        chosen = explicit
    else:
        chosen = None
        for candidate in (os.path.join(_PROJECT_ROOT, "agent", "config.json"),
                          os.path.join(_PROJECT_ROOT, "agent",
                                       "config.example.json")):
            if os.path.isfile(candidate):
                chosen = candidate
                break
    if chosen:
        try:
            with open(chosen, encoding="utf-8") as fh:
                data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ConfigError(
                f"config file {chosen} is not valid JSON: {exc} "
                f"(line {exc.lineno}, column {exc.colno})") from exc
        except OSError as exc:
            raise ConfigError(f"cannot read config file {chosen}: {exc}") \
                from exc
    cfg = validate_config(_apply_env(data, env))
    cfg["_config_path"] = chosen
    return cfg


_SECRET_KEYS = {"password", "dashboard_password", "secret_key"}


def redact_config(cfg: dict) -> dict:
    """Deep copy with secret values replaced by '***' (safe to log/print)."""
    def walk(node):
        if isinstance(node, dict):
            return {k: ("***" if k in _SECRET_KEYS and v else walk(v))
                    for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node
    return walk(cfg)
