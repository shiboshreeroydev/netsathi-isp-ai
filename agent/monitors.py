"""Monitoring probes (NetSathi v2.0 — Develop and design: Shiboshree Roy).

Monitoring probes and device clients for NetSathi.

Stdlib-first: ping/tcp/http/dns probes, /proc based system metrics, a lazy
paramiko SSH runner (clear error when paramiko is absent), and a real
MikroTik RouterOS API client implemented over a raw socket (port 8728,
length-encoded words, modern ``/login`` with ``=name=``/``=password=``,
plus the legacy MD5 challenge-response login for old RouterOS).
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request

__all__ = [
    "ping_check", "tcp_check", "http_check", "dns_check",
    "system_metrics", "SSHRunner", "MikroTikAPI", "MikroTikError",
    "check_with_retry", "backoff_delay",
]


def _result(ok: bool, started: float, detail: str) -> dict:
    return {
        "ok": bool(ok),
        "latency_ms": round((time.monotonic() - started) * 1000, 2),
        "detail": detail,
    }


def _icmp_ping(host: str, timeout: float) -> bool | None:
    """ICMP echo via socket (unprivileged DGRAM first, then RAW).

    Returns True/False for reply/no-reply, or None when the OS forbids
    ICMP sockets entirely (host state genuinely unknown)."""
    import struct
    try:
        addr = socket.gethostbyname(host)
    except OSError:
        return False
    payload = b"netsathi-ping"
    ident = os.getpid() & 0xFFFF
    header = struct.pack("!BBHHH", 8, 0, 0, ident, 1)
    data = header + payload
    if len(data) % 2:
        data += b"\x00"
    checksum = sum(struct.unpack(f"!{len(data) // 2}H", data))
    checksum = (checksum >> 16) + (checksum & 0xFFFF)
    checksum += checksum >> 16
    packet = struct.pack("!BBHHH", 8, 0, ~checksum & 0xFFFF, ident, 1) + payload
    for sock_type in (socket.SOCK_DGRAM, socket.SOCK_RAW):
        try:
            sock = socket.socket(socket.AF_INET, sock_type, socket.IPPROTO_ICMP)
        except (PermissionError, OSError):
            continue
        try:
            sock.settimeout(timeout)
            sock.sendto(packet, (addr, 0))
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                reply, _peer = sock.recvfrom(1024)
                # RAW replies include the IP header; DGRAM replies don't.
                icmp = reply[20:] if sock_type == socket.SOCK_RAW else reply
                if len(icmp) >= 1 and icmp[0] == 0:  # echo reply
                    return True
            return False
        except (TimeoutError, socket.timeout):
            return False
        except OSError:
            continue
        finally:
            sock.close()
    return None


def ping_check(host: str, timeout: float = 2.0, count: int = 1) -> dict:
    """ICMP ping via the system ping binary, with an ICMP-socket fallback
    when the binary is missing or raw sockets are blocked (some VMs)."""
    started = time.monotonic()
    if not host:
        return _result(False, started, "no host given")
    ping = shutil.which("ping")
    if not ping:
        reply = _icmp_ping(host, timeout)
        if reply is None:
            return _result(False, started,
                           "ping unavailable: no ping binary and ICMP "
                           "sockets not permitted in this environment")
        return _result(reply, started,
                       f"ICMP reply from {host}" if reply
                       else f"no ICMP reply from {host}")
    if platform.system().lower().startswith("win"):
        cmd = [ping, "-n", str(count), "-w", str(int(timeout * 1000)), host]
    else:
        cmd = [ping, "-c", str(count), "-W", str(max(1, int(timeout))), host]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout * count + 3)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _result(False, started, f"ping error: {exc}")
    out = (proc.stdout or "") + (proc.stderr or "")
    m = re.search(r"time[=<]\s*([\d.]+)\s*ms", out)
    if proc.returncode == 0:
        res = _result(True, started, f"reply from {host}")
        if m:
            res["latency_ms"] = float(m.group(1))
        return res
    if "operation not permitted" in out.lower() \
            or "permission denied" in out.lower() or "socktype" in out.lower():
        reply = _icmp_ping(host, timeout)
        if reply is None:
            return _result(False, started,
                           "ICMP ping not permitted in this environment "
                           "(raw socket blocked); host state unknown")
        return _result(reply, started,
                       f"ICMP reply from {host}" if reply
                       else f"no ICMP reply from {host}")
    detail = "no reply (host unreachable or ICMP blocked)"
    for line in out.splitlines():
        if "unreachable" in line.lower() or "unknown host" in line.lower() \
                or "name or service" in line.lower():
            detail = line.strip()
            break
    return _result(False, started, detail)


def tcp_check(host: str, port: int, timeout: float = 3.0) -> dict:
    started = time.monotonic()
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return _result(True, started, f"TCP {host}:{port} open")
    except OSError as exc:
        return _result(False, started, f"TCP {host}:{port} failed: {exc}")


def http_check(url: str, timeout: float = 5.0) -> dict:
    started = time.monotonic()
    if not re.match(r"^https?://", url or ""):
        url = "http://" + (url or "")
    req = urllib.request.Request(url, headers={"User-Agent": "NetSathi/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            resp.read(512)
        return _result(200 <= status < 400, started, f"HTTP {status} from {url}")
    except urllib.error.HTTPError as exc:
        # A 4xx still proves the server is up; 5xx is a failure.
        return _result(exc.code < 500, started, f"HTTP {exc.code} from {url}")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return _result(False, started, f"HTTP check failed for {url}: {exc}")


def dns_check(hostname: str, timeout: float = 3.0) -> dict:
    """Resolve a hostname with the system resolver (timed)."""
    started = time.monotonic()
    old = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout)
    try:
        infos = socket.getaddrinfo(hostname, None)
        addrs = sorted({info[4][0] for info in infos})
        return _result(True, started, f"{hostname} -> {', '.join(addrs[:4])}")
    except (socket.gaierror, OSError, UnicodeError) as exc:
        return _result(False, started, f"DNS resolution failed for {hostname}: {exc}")
    finally:
        socket.setdefaulttimeout(old)


def system_metrics() -> dict:
    """CPU load / memory / disk snapshot. psutil if present, else /proc."""
    metrics: dict = {"source": "proc"}
    try:
        import psutil  # optional, lazy
        vm = psutil.virtual_memory()
        metrics.update({
            "source": "psutil",
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "cpu_count": psutil.cpu_count(),
            "mem_total_mb": round(vm.total / 1048576, 1),
            "mem_used_mb": round(vm.used / 1048576, 1),
            "mem_percent": vm.percent,
        })
    except Exception:
        metrics["cpu_count"] = os.cpu_count()
        try:
            metrics["load_1m"], metrics["load_5m"], metrics["load_15m"] = \
                [round(x, 2) for x in os.getloadavg()]
        except (OSError, AttributeError):
            pass
        try:
            info = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    key, _, rest = line.partition(":")
                    parts = rest.split()
                    if parts and parts[0].isdigit():
                        info[key.strip()] = int(parts[0])  # kB
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            if total:
                metrics["mem_total_mb"] = round(total / 1024, 1)
                metrics["mem_used_mb"] = round((total - avail) / 1024, 1)
                metrics["mem_percent"] = round(100.0 * (total - avail) / total, 1)
        except OSError:
            pass
        try:
            with open("/proc/uptime", encoding="utf-8") as fh:
                metrics["uptime_s"] = float(fh.read().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    try:
        usage = shutil.disk_usage(os.path.abspath(os.sep))
        metrics["disk_total_gb"] = round(usage.total / 1073741824, 2)
        metrics["disk_used_gb"] = round(usage.used / 1073741824, 2)
        metrics["disk_free_gb"] = round(usage.free / 1073741824, 2)
        metrics["disk_percent"] = round(100.0 * usage.used / usage.total, 1) \
            if usage.total else None
    except OSError:
        pass
    return metrics


class SSHRunner:
    """Run commands over SSH via paramiko (optional dependency, lazy import).

    Raises a clear RuntimeError at construction if paramiko is not installed,
    so the rest of the agent keeps working without it.
    """

    def __init__(self, host: str, username: str, password: str | None = None,
                 port: int = 22, key_filename: str | None = None,
                 timeout: float = 10.0, allow_unknown_host_keys: bool = False):
        # v2 hardening: unknown host keys are REJECTED by default (system
        # known_hosts is loaded). allow_unknown_host_keys=True restores the
        # v1 auto-accept behaviour — only for a trusted lab network.
        try:
            import paramiko
        except ImportError as exc:
            raise RuntimeError(
                "paramiko is not installed; SSH execution is unavailable. "
                "Install it with: pip install paramiko"
            ) from exc
        self._paramiko = paramiko
        self.host, self.username, self.port = host, username, port
        self._password, self._key = password, key_filename
        self._timeout = timeout
        self._allow_unknown = allow_unknown_host_keys
        self._client = None

    def connect(self):
        client = self._paramiko.SSHClient()
        try:
            client.load_system_host_keys()
        except Exception:
            pass
        client.set_missing_host_key_policy(
            self._paramiko.AutoAddPolicy() if self._allow_unknown
            else self._paramiko.RejectPolicy())
        client.connect(self.host, port=self.port, username=self.username,
                       password=self._password, key_filename=self._key,
                       timeout=self._timeout)
        self._client = client
        return self

    def run(self, command: str, timeout: float = 30.0) -> dict:
        if self._client is None:
            self.connect()
        _stdin, stdout, stderr = self._client.exec_command(command, timeout=timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        code = stdout.channel.recv_exit_status()
        return {"ok": code == 0, "exit_code": code, "stdout": out, "stderr": err}

    # Callable form so an SSHRunner can be an Executor runner directly.
    def __call__(self, action: dict) -> dict:
        return self.run(action["command"])

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()


class MikroTikError(RuntimeError):
    pass


class MikroTikAPI:
    """RouterOS API client (raw socket, port 8728 by default).

    Implements the real wire protocol: each word is prefixed with a
    variable-length length encoding, a sentence is a sequence of words
    terminated by a zero-length word. Login uses the modern form
    (RouterOS >= 6.43): ``/login`` with ``=name=`` and ``=password=``;
    if the router answers with a legacy ``=ret=`` challenge, the MD5
    challenge-response login is completed automatically.
    """

    def __init__(self, host: str, username: str, password: str,
                 port: int = 8728, timeout: float = 10.0):
        self.host, self.username, self._password = host, username, password
        self.port, self.timeout = port, timeout
        self._sock: socket.socket | None = None

    # -- wire encoding ----------------------------------------------------
    @staticmethod
    def _encode_length(length: int) -> bytes:
        if length < 0x80:
            return bytes([length])
        if length < 0x4000:
            return (length | 0x8000).to_bytes(2, "big")
        if length < 0x200000:
            return (length | 0xC00000).to_bytes(3, "big")
        if length < 0x10000000:
            return (length | 0xE0000000).to_bytes(4, "big")
        return b"\xf0" + length.to_bytes(4, "big")

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise MikroTikError("connection closed by router")
            buf += chunk
        return buf

    def _read_length(self) -> int:
        first = self._read_exact(1)[0]
        if first < 0x80:
            return first
        if first < 0xC0:
            return ((first & 0x3F) << 8) + self._read_exact(1)[0]
        if first < 0xE0:
            rest = self._read_exact(2)
            return ((first & 0x1F) << 16) + (rest[0] << 8) + rest[1]
        if first < 0xF0:
            rest = self._read_exact(3)
            return ((first & 0x0F) << 24) + int.from_bytes(rest, "big")
        return int.from_bytes(self._read_exact(4), "big")

    def _write_word(self, word: str) -> None:
        data = word.encode("utf-8")
        self._sock.sendall(self._encode_length(len(data)) + data)

    def _read_word(self) -> str:
        length = self._read_length()
        if length == 0:
            return ""
        return self._read_exact(length).decode("utf-8", "replace")

    def _send_sentence(self, words: list[str]) -> None:
        for word in words:
            self._write_word(word)
        self._write_word("")  # zero-length word terminates the sentence

    def _read_sentence(self) -> list[str]:
        words = []
        while True:
            word = self._read_word()
            if word == "":
                return words
            words.append(word)

    # -- session ----------------------------------------------------------
    def connect(self) -> "MikroTikAPI":
        self._sock = socket.create_connection((self.host, self.port),
                                              timeout=self.timeout)
        self._sock.settimeout(self.timeout)
        self._send_sentence(["/login", f"=name={self.username}",
                             f"=password={self._password}"])
        reply = self._read_sentence()
        attrs = self._parse_attrs(reply[1:]) if reply else {}
        if reply and reply[0] == "!done" and "ret" in attrs:
            # Legacy RouterOS (< 6.43) challenge-response.
            challenge = bytes.fromhex(attrs["ret"])
            digest = hashlib.md5(b"\x00" + self._password.encode() + challenge)
            self._send_sentence(["/login", f"=name={self.username}",
                                 f"=response=00{digest.hexdigest()}"])
            reply = self._read_sentence()
        if not reply or reply[0] != "!done":
            self.close()
            raise MikroTikError(f"MikroTik login failed: {reply}")
        return self

    @staticmethod
    def _parse_attrs(words: list[str]) -> dict:
        attrs = {}
        for word in words:
            if word.startswith("="):
                key, _, value = word[1:].partition("=")
                attrs[key] = value
            elif word:
                attrs[word] = ""
        return attrs

    def command(self, cmd: str, attrs: dict | list | None = None) -> list[dict]:
        """Send a command sentence, e.g. command('/interface/print').

        ``attrs`` may be a dict ({'name': 'ether1'} -> '=name=ether1',
        {'.proplist': 'name,running'}) or a raw word list
        (['?type=ether', '=comment=uplink']). Returns one dict per
        '!re' reply sentence; raises MikroTikError on '!trap'/'!fatal'.
        """
        if self._sock is None:
            self.connect()
        words = [cmd]
        if isinstance(attrs, dict):
            words += [f"={k}={v}" for k, v in attrs.items()]
        elif attrs:
            words += list(attrs)
        self._send_sentence(words)
        rows: list[dict] = []
        while True:
            sentence = self._read_sentence()
            if not sentence:
                continue
            tag = sentence[0]
            if tag == "!re":
                rows.append(self._parse_attrs(sentence[1:]))
            elif tag == "!done":
                done_attrs = self._parse_attrs(sentence[1:])
                if done_attrs:
                    rows.append(done_attrs)
                return rows
            elif tag in ("!trap", "!fatal"):
                raise MikroTikError(f"{cmd} failed: {self._parse_attrs(sentence[1:])}")
            # '!empty' and anything else: keep reading until '!done'.

    def close(self):
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------
# Retry with exponential backoff + jitter (v2)
# --------------------------------------------------------------------------

def backoff_delay(attempt: int, base_delay: float = 1.0,
                  max_delay: float = 30.0, rand=None) -> float:
    """Delay before retry `attempt` (0-based): base * 2**attempt, capped,
    with full jitter in [0, capped]. `rand` injectable for tests."""
    import random
    capped = min(float(max_delay), float(base_delay) * (2 ** attempt))
    return (rand or random.random)() * capped if capped > 0 else 0.0


def check_with_retry(check_fn, max_attempts: int = 3,
                     base_delay: float = 1.0, max_delay: float = 30.0,
                     sleep_fn=None, rand=None, should_stop=None) -> dict:
    """Run check_fn() until it returns ok=True or attempts run out.

    A transient blip (one dropped ping) must not open an incident, so
    failures are retried with backoff+jitter. The returned result carries
    `attempts`. If should_stop() becomes true (graceful shutdown), retrying
    stops immediately and the last result is returned.
    """
    attempts = max(1, int(max_attempts))
    result: dict = {"ok": False, "detail": "check did not run"}
    for attempt in range(attempts):
        result = check_fn()
        result = dict(result)
        result["attempts"] = attempt + 1
        if result.get("ok") or attempt == attempts - 1:
            return result
        if should_stop is not None and should_stop():
            return result
        delay = backoff_delay(attempt, base_delay, max_delay, rand=rand)
        if delay > 0:
            (sleep_fn or time.sleep)(delay)
    return result
