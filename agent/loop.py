"""NetSathi v2.0 monitoring loop.

NetSathi v2.0 — Develop and design: Shiboshree Roy

run_once(): check every configured target (failed checks retried with
exponential backoff + jitter, each probe timeout-bounded); on failure
diagnose via the inference backend (GGUF / PyTorch bundle / rules, honestly
labelled), open an incident, walk it detected -> diagnosed -> fixing,
execute the playbook under the configured safety mode (default dry-run),
re-check the target to verify, then verified -> closed on success or leave
it in "fixing" escalated for a human. run_forever() repeats on an interval
and shuts down gracefully on SIGTERM/SIGINT (finishes the current cycle,
never starts a new one; retry sleeps abort immediately).

CLI: python -m agent.loop --config config.json --mode dry-run --once
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time

try:
    from . import __version__
    from .config import ConfigError, load_config, validate_config
    from .diagnosis import diagnose
    from .inference import get_engine
    from .logging_setup import setup_logging
    from .monitors import (check_with_retry, dns_check, http_check,
                           ping_check, tcp_check)
    from .playbook import MODES, Executor
    from .store import IncidentStore
except ImportError:  # run as a loose script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agent import __version__
    from agent.config import ConfigError, load_config, validate_config
    from agent.diagnosis import diagnose
    from agent.inference import get_engine
    from agent.logging_setup import setup_logging
    from agent.monitors import (check_with_retry, dns_check, http_check,
                                ping_check, tcp_check)
    from agent.playbook import MODES, Executor
    from agent.store import IncidentStore

__all__ = ["AgentLoop", "main", "load_config", "check_target", "IDENTITY"]

log = logging.getLogger("netsathi.agent")
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDENTITY = "NetSathi v2.0 — Develop and design: Shiboshree Roy"


def _resolve(path: str | None, default: str) -> str:
    path = path or default
    return path if os.path.isabs(path) else os.path.join(_PROJECT_ROOT, path)


def check_target(target: dict) -> dict:
    kind = (target.get("type") or "ping").lower()
    timeout = min(max(float(target.get("timeout", 3)), 0.1), 60.0)
    if kind == "ping":
        result = ping_check(target.get("host", ""), timeout=timeout)
    elif kind == "tcp":
        result = tcp_check(target.get("host", ""), int(target.get("port", 80)),
                           timeout=timeout)
    elif kind == "http":
        result = http_check(target.get("url") or target.get("host", ""),
                            timeout=timeout)
    elif kind == "dns":
        result = dns_check(target.get("host", ""), timeout=timeout)
    else:
        result = {"ok": False, "latency_ms": 0.0,
                  "detail": f"unknown target type {kind!r}"}
    return {"name": target.get("name", kind), "type": kind, **result}


class AgentLoop:
    def __init__(self, config: dict | None = None):
        # Full schema validation: a bad config fails here, loudly, with
        # every problem listed — not mid-cycle at 3am.
        self.config = validate_config(config or {})
        self.mode = self.config["mode"]
        self.interval = float(self.config["interval"])
        self.targets = self.config["targets"]
        self.retry = self.config["retry"]
        self.store = IncidentStore(_resolve(
            self.config["store_path"], os.path.join("agent", "incidents.db")))
        self.audit_path = _resolve(self.config["audit_path"],
                                   os.path.join("agent", "audit.jsonl"))
        self.checkpoint_dir = self.config["checkpoint_dir"]
        self.gguf_path = self.config["gguf_path"]
        self.engine = get_engine(
            checkpoint_dir=self.checkpoint_dir, gguf_path=self.gguf_path,
            preference=self.config["inference_backend"])
        self._stop = threading.Event()
        self.started_at = time.monotonic()
        self.checks_total = 0
        self.checks_failed = 0
        self.fixes_by_mode: dict[str, int] = {}
        runner = self.config.get("runner") or self._ssh_runner_from_config()
        self.executor = Executor(
            mode=self.mode, audit_path=self.audit_path,
            approval_callback=self.config.get("approval_callback"),
            runner=runner)
        if self.mode in ("approval", "auto") and runner is None:
            log.warning(
                "mode=%s but no SSH runner configured: router/ap actions "
                "will be skipped-no-runner (linux actions run locally). "
                "Set config.ssh + NETSATHI_SSH_PASSWORD to enable.",
                self.mode)

    def _ssh_runner_from_config(self):
        ssh = self.config.get("ssh") or {}
        if not ssh.get("host"):
            return None
        try:
            from .monitors import SSHRunner
        except ImportError:
            from agent.monitors import SSHRunner
        try:
            return SSHRunner(ssh["host"], ssh["username"],
                             password=ssh.get("password"),
                             port=int(ssh.get("port", 22)),
                             key_filename=ssh.get("key_filename"),
                             timeout=float(ssh.get("timeout", 10)))
        except RuntimeError as exc:  # paramiko absent: honest, not fatal
            log.warning("SSH runner unavailable: %s", exc)
            return None

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def install_signal_handlers(self) -> None:
        """SIGTERM/SIGINT -> stop after current cycle. Main thread only."""
        def _handler(signum, _frame):
            log.info("received signal %s; shutting down gracefully "
                     "(finishing current cycle)", signum)
            self.stop()
        try:
            signal.signal(signal.SIGTERM, _handler)
            signal.signal(signal.SIGINT, _handler)
        except (ValueError, OSError, AttributeError):
            pass

    def stats(self) -> dict:
        return {
            "version": __version__, "mode": self.mode,
            "uptime_s": round(time.monotonic() - self.started_at, 1),
            "checks_total": self.checks_total,
            "checks_failed": self.checks_failed,
            "fixes_by_mode": dict(self.fixes_by_mode),
            "backend": self.engine.status(),
        }

    def _check_with_retry(self, target: dict) -> dict:
        return check_with_retry(
            lambda: check_target(target),
            max_attempts=int(self.retry["max_attempts"]),
            base_delay=float(self.retry["base_delay"]),
            max_delay=float(self.retry["max_delay"]),
            should_stop=lambda: self._stop.is_set())

    def _handle_failure(self, target: dict, check: dict) -> dict:
        hint = target.get("fault_hint", "")
        text = (f"{check['name']} {check['type']} check failed "
                f"host={target.get('host', '')} url={target.get('url', '')} "
                f"{check['detail']} {hint}").strip()
        diagnosis = diagnose(text, engine=self.engine)
        incident_id = self.store.create(
            fault=diagnosis["fault"], source=diagnosis["source"],
            detail=f"{text} | backend: {diagnosis.get('backend')} "
                   f"({diagnosis.get('backend_detail')}) | root cause: "
                   f"{diagnosis['root_cause']}")
        self.store.update(incident_id, status="diagnosed")
        self.store.update(incident_id, status="fixing")
        results = self.executor.execute(diagnosis["fault"])
        self.fixes_by_mode[self.mode] = self.fixes_by_mode.get(self.mode, 0) + 1
        self.store.increment_stats({f"fixes_{self.mode}": 1})
        recheck = check_target(target)
        if recheck["ok"]:
            self.store.update(incident_id, status="verified", actions=results,
                              detail=f"verified after {self.mode} playbook run; "
                                     f"{recheck['detail']}")
            incident = self.store.update(incident_id, status="closed")
            outcome = "closed"
        else:
            incident = self.store.update(
                incident_id, actions=results,
                detail=f"ESCALATED: still failing after {self.mode} playbook "
                       f"run ({recheck['detail']}); needs operator. "
                       f"Verify: {diagnosis['verify']}")
            outcome = "escalated"
        log.warning("incident #%s fault=%s source=%s backend=%s outcome=%s",
                    incident_id, diagnosis["fault"], diagnosis["source"],
                    diagnosis.get("backend"), outcome,
                    extra={"incident_id": incident_id,
                           "fault": diagnosis["fault"], "outcome": outcome})
        return {"incident_id": incident_id, "fault": diagnosis["fault"],
                "source": diagnosis["source"],
                "backend": diagnosis.get("backend"),
                "backend_detail": diagnosis.get("backend_detail"),
                "confidence": diagnosis["confidence"], "outcome": outcome,
                "status": incident["status"], "actions": results,
                "recheck": recheck}

    def run_once(self) -> dict:
        checks, incidents = [], []
        for target in self.targets:
            if self._stop.is_set():
                log.info("shutdown requested; skipping remaining targets")
                break
            check = self._check_with_retry(target)
            checks.append(check)
            self.checks_total += 1
            if not check["ok"]:
                self.checks_failed += 1
                incidents.append(self._handle_failure(target, check))
        self.store.increment_stats({
            "checks_total": len(checks),
            "checks_failed": sum(1 for c in checks if not c["ok"])})
        return {"ok": all(c["ok"] for c in checks), "mode": self.mode,
                "backend": self.engine.backend_name,
                "checks": checks, "incidents": incidents}

    def run_forever(self, interval: float | None = None) -> None:
        interval = self.interval if interval is None else float(interval)
        self.install_signal_handlers()
        log.info("%s | agent running: mode=%s targets=%d interval=%ss "
                 "backend=%s (SIGTERM/Ctrl+C to stop)",
                 IDENTITY, self.mode, len(self.targets), interval,
                 self.engine.backend_name)
        while not self._stop.is_set():
            try:
                summary = self.run_once()
                state = "OK" if summary["ok"] else \
                    f"{len(summary['incidents'])} incident(s)"
                log.info("checks=%d %s", len(summary["checks"]), state)
            except Exception:
                log.exception("agent cycle failed; continuing")
            self._stop.wait(timeout=interval)  # interruptible sleep
        log.info("NetSathi agent stopped gracefully.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="netsathi-agent",
                                     description="NetSathi ISP AI agent loop")
    parser.add_argument("--config", default=None,
                        help="path to config.json (default: agent/config.json "
                             "or agent/config.example.json)")
    parser.add_argument("--mode", choices=MODES, default=None,
                        help="safety mode override")
    parser.add_argument("--interval", type=float, default=None,
                        help="seconds between runs in continuous mode")
    parser.add_argument("--once", action="store_true",
                        help="run a single check cycle and exit")
    parser.add_argument("--log-level", default=None,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-format", default=None, choices=["text", "json"])
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.mode:
            config["mode"] = args.mode
        if args.interval is not None:
            config["interval"] = args.interval
        if args.log_level:
            config["log_level"] = args.log_level
        if args.log_format:
            config["log_format"] = args.log_format
        config = validate_config(config)
    except ConfigError as exc:
        print(f"NetSathi config error:\n{exc}", file=sys.stderr)
        return 2
    setup_logging(level=config["log_level"], log_format=config["log_format"],
                  log_path=_resolve(config["log_path"], "")
                  if config["log_path"] else None,
                  max_bytes=config["log_max_bytes"],
                  backup_count=config["log_backup_count"])
    loop = AgentLoop(config)
    if args.once:
        log.info("%s | single cycle: mode=%s backend=%s",
                 IDENTITY, loop.mode, loop.engine.backend_name)
        print(json.dumps(loop.run_once(), indent=2, ensure_ascii=False))
        return 0
    loop.run_forever(interval=args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
