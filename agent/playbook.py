"""Safety-gated fix playbook for NetSathi v2.0.

NetSathi v2.0 — Develop and design: Shiboshree Roy

PLAYBOOK maps every fault slug to concrete actions
{name, command, target: router|linux|ap, reversible, rollback}.
Commands containing placeholders like <interface> are templates: fill them
in (approval mode / operator) before auto execution.

Safety model:
- Hard blacklist first: destructive commands (factory reset, rm -rf,
  DROP DATABASE, mkfs, shutdown, user removal, shell chaining, ...) are
  always rejected, whatever the allowlist says.
- Allowlist second: only known RouterOS / Linux command prefixes pass.
- Executor defaults to dry-run, which executes nothing. Approval mode
  needs an approval_callback returning True per action; auto mode runs
  through an injected runner (SSH / MikroTik API / local subprocess for
  linux-target actions). Every action is appended to a JSONL audit log.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import threading
from datetime import datetime, timezone

__all__ = ["PLAYBOOK", "is_command_allowed", "check_command", "Executor", "MODES"]

MODES = ("dry-run", "approval", "auto")


def _a(name, command, target, reversible=True, rollback=None):
    return {"name": name, "command": command, "target": target,
            "reversible": reversible, "rollback": rollback}


PLAYBOOK: dict[str, list[dict]] = {
    "pppoe_auth_failure": [
        _a("Check recent PPPoE auth errors in router log",
           '/log print where topics~"pppoe"', "router"),
        _a("Verify the PPPoE secret exists and is enabled (fill <username>)",
           '/ppp secret print where name="<username>"', "router"),
        _a("Re-enable the PPPoE secret if it was disabled (fill <username>)",
           '/ppp secret enable [find name="<username>"]', "router",
           rollback='/ppp secret disable [find name="<username>"]'),
        _a("Confirm profile/pool assigned to the secret is valid",
           "/ppp profile print", "router"),
    ],
    "pppoe_server_down": [
        _a("Check PPPoE server status on all interfaces",
           "/interface pppoe-server server print", "router"),
        _a("Enable the PPPoE server (fill <interface>, e.g. ether2)",
           "/interface pppoe-server server enable [find interface=<interface>]",
           "router",
           rollback="/interface pppoe-server server disable [find interface=<interface>]"),
        _a("Check active PPPoE sessions are coming up",
           "/ppp active print count-only", "router"),
    ],
    "dhcp_pool_exhausted": [
        _a("Check pool usage vs size", "/ip pool print detail", "router"),
        _a("Check DHCP leases held", "/ip dhcp-server lease print count-only", "router"),
        _a("Enlarge the pool range (fill <pool> and a free <range>, e.g. 192.168.10.10-192.168.10.250)",
           "/ip pool set <pool> ranges=<range>", "router",
           rollback="/ip pool set <pool> ranges=<old-range>"),
        _a("Shorten lease time so stale leases recycle (fill <server>)",
           "/ip dhcp-server set <server> lease-time=1h", "router",
           rollback="/ip dhcp-server set <server> lease-time=3d"),
    ],
    "nat_masquerade_missing": [
        _a("Inspect NAT rules", "/ip firewall nat print", "router"),
        _a("Add srcnat masquerade on the WAN interface (fill <wan>, e.g. ether1)",
           '/ip firewall nat add chain=srcnat out-interface=<wan> action=masquerade comment="NetSathi NAT fix"',
           "router",
           rollback='/ip firewall nat disable [find comment="NetSathi NAT fix"]'),
        _a("Verify default route leaves via the same WAN", "/ip route print", "router"),
    ],
    "queue_bandwidth_saturation": [
        _a("List queues with live rates", "/queue simple print stats", "router"),
        _a("Raise the saturated queue limit (fill <queue> and <limit>, e.g. 20M/20M)",
           '/queue simple set [find name="<queue>"] max-limit=<limit>', "router",
           rollback='/queue simple set [find name="<queue>"] max-limit=<old-limit>'),
        _a("Check interface traffic to confirm saturation",
           "/interface monitor-traffic <interface> once", "router"),
    ],
    "hotspot_login_failure": [
        _a("Check hotspot server and profile", "/ip hotspot print detail", "router"),
        _a("Check hotspot user exists/enabled (fill <username>)",
           '/ip hotspot user print where name="<username>"', "router"),
        _a("Re-enable hotspot user (fill <username>)",
           '/ip hotspot user enable [find name="<username>"]', "router",
           rollback='/ip hotspot user disable [find name="<username>"]'),
        _a("Check walled-garden / login page reachability",
           "/ip hotspot walled-garden print", "router"),
    ],
    "radius_auth_failure": [
        _a("Check RADIUS client config (server, secret, ports)",
           "/radius print detail", "router"),
        _a("Ping the RADIUS server from the router (fill <radius-ip>)",
           "/tool ping <radius-ip> count=3", "router"),
        _a("Check RADIUS service status on the Linux server",
           "systemctl status freeradius", "linux"),
        _a("Restart FreeRADIUS if it is down",
           "systemctl restart freeradius", "linux",
           rollback="systemctl restart freeradius"),
    ],
    "interface_flapping": [
        _a("Check link state and error counters (fill <interface>)",
           "/interface ethernet print stats where name=<interface>", "router"),
        _a("Check recent link up/down log entries",
           '/log print where message~"link"', "router"),
        _a("Pin speed/duplex to stop auto-negotiation flapping (fill <interface>)",
           "/interface ethernet set <interface> auto-negotiation=no speed=100Mbps full-duplex=yes",
           "router",
           rollback="/interface ethernet set <interface> auto-negotiation=yes"),
    ],
    "router_cpu_overload": [
        _a("Check CPU/memory/uptime", "/system resource print", "router"),
        _a("Find the process eating CPU", "/tool profile cpu=all", "router"),
        _a("Check connection tracking load", "/ip firewall connection print count-only", "router"),
        _a("Disable a runaway torch/sniffer session if present (manual check first)",
           "/tool sniffer print", "router"),
    ],
    "router_memory_exhaustion": [
        _a("Check free memory", "/system resource print", "router"),
        _a("Check connection table size", "/ip firewall connection print count-only", "router"),
        _a("Reduce DNS cache size to free RAM",
           "/ip dns set cache-size=2048KiB", "router",
           rollback="/ip dns set cache-size=8192KiB"),
        _a("Check logs for memory warnings", '/log print where message~"memory"', "router"),
    ],
    "dns_failure": [
        _a("Check router DNS servers and cache", "/ip dns print", "router"),
        _a("Point router at working resolvers",
           "/ip dns set servers=8.8.8.8,1.1.1.1 allow-remote-requests=yes", "router",
           rollback="/ip dns set servers=<old-servers>"),
        _a("Flush stale DNS cache", "/ip dns cache flush", "router", reversible=False),
        _a("Verify resolution from a Linux host", "dig +short example.com", "linux"),
    ],
    "uplink_down": [
        _a("Check WAN interface link state (fill <wan>)",
           "/interface ethernet print where name=<wan>", "router"),
        _a("Check default route and gateway reachability", "/ip route print", "router"),
        _a("Ping the upstream gateway (fill <gateway>)",
           "/tool ping <gateway> count=3", "router"),
        _a("Re-enable the WAN interface if disabled (fill <wan>)",
           "/interface enable <wan>", "router", rollback="/interface disable <wan>"),
    ],
    "ip_conflict": [
        _a("Check ARP table for duplicate MACs on the conflicted IP (fill <ip>)",
           "/ip arp print where address=<ip>", "router"),
        _a("Check DHCP leases for the conflicted IP (fill <ip>)",
           "/ip dhcp-server lease print where address=<ip>", "router"),
        _a("Make the correct lease static so the pool stops re-offering it (fill <ip>)",
           "/ip dhcp-server lease make-static [find address=<ip>]", "router",
           reversible=False),
    ],
    "arp_issue": [
        _a("Inspect ARP table", "/ip arp print", "router"),
        _a("Check interface ARP mode is enabled (fill <interface>)",
           "/interface ethernet print where name=<interface>", "router"),
        _a("Set ARP mode back to enabled (fill <interface>)",
           "/interface ethernet set <interface> arp=enabled", "router",
           rollback="/interface ethernet set <interface> arp=reply-only"),
        _a("Ping the silent host to repopulate ARP (fill <ip>)",
           "/tool ping <ip> count=3", "router"),
    ],
    "firewall_misconfig": [
        _a("Inspect filter rules in order", "/ip firewall filter print", "router"),
        _a("Disable the suspect blocking rule only (fill <rule-number>; verify first)",
           "/ip firewall filter disable <rule-number>", "router",
           rollback="/ip firewall filter enable <rule-number>"),
        _a("Confirm established/related accept rule exists",
           '/ip firewall filter print where action=accept', "router"),
    ],
    "ntp_clock_drift": [
        _a("Check current clock", "/system clock print", "router"),
        _a("Enable NTP client against public pool servers",
           "/system ntp client set enabled=yes servers=pool.ntp.org", "router",
           rollback="/system ntp client set enabled=no"),
        _a("Verify NTP sync status", "/system ntp client print", "router"),
        _a("Check Linux server time sync", "timedatectl status", "linux"),
    ],
    "firmware_bug": [
        _a("Record RouterOS version and board info", "/system resource print", "router"),
        _a("Check routerboard firmware version", "/system routerboard print", "router"),
        _a("Collect recent error logs before planning an upgrade",
           '/log print where topics~"error"', "router"),
        _a("Plan the RouterOS upgrade in a maintenance window (manual, never auto)",
           "/system package print", "router"),
    ],
    "nginx_down": [
        _a("Check nginx service status", "systemctl status nginx", "linux"),
        _a("Validate nginx configuration", "nginx -t", "linux"),
        _a("Restart nginx", "systemctl restart nginx", "linux",
           rollback="systemctl restart nginx"),
        _a("Tail recent nginx errors", "journalctl -u nginx -n 50 --no-pager", "linux"),
    ],
    "apache_down": [
        _a("Check Apache service status", "systemctl status apache2", "linux"),
        _a("Validate Apache configuration", "apachectl configtest", "linux"),
        _a("Restart Apache", "systemctl restart apache2", "linux",
           rollback="systemctl restart apache2"),
        _a("Tail recent Apache errors", "journalctl -u apache2 -n 50 --no-pager", "linux"),
    ],
    "disk_full": [
        _a("Check filesystem usage", "df -h", "linux"),
        _a("Vacuum old journal logs (keeps last 7 days)",
           "journalctl --vacuum-time=7d", "linux", reversible=False),
        _a("Force log rotation", "logrotate -f /etc/logrotate.conf", "linux",
           reversible=False),
        _a("Re-check free space", "df -h", "linux"),
    ],
    "mysql_down": [
        _a("Check MySQL/MariaDB service status", "systemctl status mysql", "linux"),
        _a("Tail recent MySQL errors", "journalctl -u mysql -n 50 --no-pager", "linux"),
        _a("Restart MySQL", "systemctl restart mysql", "linux",
           rollback="systemctl restart mysql"),
        _a("Ping the database after restart", "mysqladmin ping", "linux"),
    ],
    "high_load_linux": [
        _a("Check load averages", "uptime", "linux"),
        _a("Check memory pressure", "free -h", "linux"),
        _a("List top CPU processes", "ps aux --sort=-%cpu", "linux"),
        _a("Check recent kernel/service errors", "journalctl -p err -n 30 --no-pager", "linux"),
    ],
    "port_conflict": [
        _a("Find which process holds the port (fill <port>)",
           "ss -tlnp", "linux"),
        _a("Check the intended service status (fill <service>)",
           "systemctl status <service>", "linux"),
        _a("Restart the intended service once the port is free (fill <service>)",
           "systemctl restart <service>", "linux",
           rollback="systemctl restart <service>"),
    ],
    "wifi_channel_interference": [
        _a("Scan neighbouring APs and channel usage (fill <wlan>)",
           "/interface wireless scan <wlan> duration=10s", "router"),
        _a("Move AP to a cleaner 2.4GHz channel (fill <wlan>; 2412=ch1, 2437=ch6, 2462=ch11)",
           "/interface wireless set <wlan> frequency=2437 channel-width=20mhz",
           "ap", rollback="/interface wireless set <wlan> frequency=<old-frequency>"),
        _a("Check registered clients after the move",
           "/interface wireless registration-table print", "ap"),
    ],
    "wifi_weak_signal": [
        _a("Check client signal strengths",
           "/interface wireless registration-table print", "ap"),
        _a("Check AP transmit power and band settings (fill <wlan>)",
           "/interface wireless print where name=<wlan>", "ap"),
        _a("Raise TX power within regulatory limits (fill <wlan> and <tx-power>)",
           "/interface wireless set <wlan> tx-power=<tx-power>", "ap",
           rollback="/interface wireless set <wlan> tx-power=<old-tx-power>"),
    ],
    "wifi_client_storm": [
        _a("Count associated clients", "/interface wireless registration-table print count-only", "ap"),
        _a("Check DHCP pool headroom for the client surge", "/ip pool print detail", "router"),
        _a("Enable client isolation to cut broadcast storms (fill <wlan>)",
           "/interface wireless set <wlan> default-forwarding=no", "ap",
           rollback="/interface wireless set <wlan> default-forwarding=yes"),
        _a("Check CPU during the storm", "/system resource print", "router"),
    ],
    "fiber_signal_loss": [
        _a("Check SFP optical levels (fill <sfp>, e.g. sfp1)",
           "/interface ethernet monitor <sfp> once", "router"),
        _a("Check link state and errors on the fiber port (fill <sfp>)",
           "/interface ethernet print stats where name=<sfp>", "router"),
        _a("Check logs for link drops on the fiber port",
           '/log print where message~"link"', "router"),
        _a("Physical fix: clean/re-seat connectors, swap patch cord, check bend radius, "
           "then re-measure RX power (target roughly -8 to -24 dBm)",
           "/interface ethernet monitor <sfp> once", "router"),
    ],
}

# --------------------------------------------------------------------------
# Command safety
# --------------------------------------------------------------------------

_BLACKLIST_PATTERNS = [
    r"reset-configuration", r"/system\s+reset", r"factory[- ]reset",
    r"/system\s+shutdown", r"/system\s+reboot", r"\bshutdown\b", r"\breboot\b",
    r"\bmkfs\b", r"\bformat\b", r"rm\s+-[a-z]*r[a-z]*f", r"rm\s+-[a-z]*f[a-z]*r",
    r"drop\s+(database|table|schema)", r"truncate\s+table",
    r"/user\s+remove", r"\buser\s+remove\b", r"/user\s+disable",
    r"remove\s*\[find", r"\bdd\s+if=", r">\s*/dev/", r":\(\)\s*\{",
    r"chmod\s+-r\s+777\s+/", r"iptables\s+-f", r"\bflush\b.*\ball\b",
    r"/system\s+package\s+uninstall", r"apt(-get)?\s+(remove|purge)",
    r"systemctl\s+(stop|disable|mask)\b", r"service\s+\S+\s+stop\b",
    r"\bkill(all)?\s+-9\b", r"/file\s+remove",
    # v2 additions: any RouterOS/Linux remove, power, wipe, account changes
    r"\bremove\b", r"\bwipefs\b", r"\bshred\b", r"\buserdel\b",
    r"\bpasswd\b", r"/user\s+(add|set)", r"systemctl\s+(poweroff|halt)",
    r"\bpoweroff\b", r"\bhalt\b", r"curl[^|]*\|\s*(sh|bash)",
    r"wget[^|]*\|\s*(sh|bash)", r"\bnc\s+-[a-z]*e\b",
]
_BLACKLIST = [re.compile(p, re.IGNORECASE) for p in _BLACKLIST_PATTERNS]

_ALLOWED_PREFIXES = (
    # RouterOS
    "/ip address", "/ip arp", "/ip dhcp-server", "/ip dns",
    "/ip firewall", "/ip hotspot", "/ip neighbor", "/ip pool",
    "/ip route", "/ip service", "/interface", "/ppp", "/queue",
    "/radius", "/system clock", "/system ntp", "/system resource",
    "/system routerboard", "/system package print", "/log",
    "/tool ping", "/tool traceroute", "/tool profile", "/tool sniffer",
    "/caps-man",
    # Linux (read-only probes + service restart/status only)
    "systemctl restart", "systemctl status", "service ",
    "nginx -t", "apachectl configtest", "df -h", "free -h", "uptime",
    "journalctl", "ss -", "dig ", "ping ", "curl ", "mysqladmin ping",
    "logrotate", "tail ", "ls ", "cat /proc", "ip addr", "ip route",
    "arp ", "iwconfig", "iw dev", "ps aux", "timedatectl status",
    "top -b",
)

_SHELL_CHAINING = re.compile(r"[;&|`]|\$\(|\n|\r|>>?|<")
_PLACEHOLDER = re.compile(r"<[a-z0-9][a-z0-9-]*>", re.IGNORECASE)


def check_command(cmd: str) -> tuple[bool, str]:
    """Return (allowed, reason). Blacklist wins over allowlist."""
    if not cmd or not cmd.strip():
        return False, "empty command"
    text = cmd.strip()
    for pattern in _BLACKLIST:
        if pattern.search(text):
            return False, f"blacklisted destructive pattern: {pattern.pattern}"
    # <placeholder> template tokens are fine; real redirection/chaining is not.
    if _SHELL_CHAINING.search(_PLACEHOLDER.sub("PLACEHOLDER", text)):
        return False, "shell chaining/redirection is not allowed"
    lowered = text.lower()
    if any(lowered.startswith(prefix) for prefix in _ALLOWED_PREFIXES):
        return True, "allowlisted"
    return False, "command prefix is not on the allowlist"


def is_command_allowed(cmd: str) -> bool:
    return check_command(cmd)[0]


# --------------------------------------------------------------------------
# Executor
# --------------------------------------------------------------------------

def _default_linux_runner(action: dict) -> dict:
    """Run a linux-target action locally (argv form, no shell)."""
    try:
        argv = shlex.split(action["command"])
    except ValueError as exc:
        return {"ok": False, "output": f"unparseable command: {exc}"}
    if any("<" in a and ">" in a for a in argv):
        return {"ok": False,
                "output": "command still has <placeholders>; fill them in first"}
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()
        return {"ok": proc.returncode == 0,
                "output": out[:2000] or f"exit code {proc.returncode}"}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "output": f"execution error: {exc}"}


class Executor:
    """Execute playbook actions under a safety mode, with JSONL audit.

    mode: "dry-run" (default, executes nothing), "approval" (each action
    needs approval_callback(action) -> True; without a callback nothing is
    approved), or "auto" (run immediately through the runner).
    runner: callable(action) -> dict/str; defaults to local subprocess for
    linux-target actions and "no runner configured" for router/ap actions
    (inject an SSHRunner / MikroTikAPI-backed callable for those).
    verify_callback: optional callable(fault, results) -> bool, called
    after real execution; its outcome is appended as a verify result.
    """

    def __init__(self, mode: str = "dry-run", audit_path: str | None = None,
                 approval_callback=None, verify_callback=None, runner=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.audit_path = audit_path
        self.approval_callback = approval_callback
        self.verify_callback = verify_callback
        self.runner = runner
        self._audit_lock = threading.Lock()

    def _audit(self, fault: str, action: dict, result: dict) -> None:
        if not self.audit_path:
            return
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "fault": fault,
            "action": {"name": action.get("name"),
                       "command": action.get("command"),
                       "target": action.get("target")},
            "mode": self.mode,
            "result": {"status": result.get("status"),
                       "ok": result.get("ok"),
                       "output": result.get("output")},
        }
        directory = os.path.dirname(os.path.abspath(self.audit_path))
        os.makedirs(directory, exist_ok=True)
        with self._audit_lock, open(self.audit_path, "a",
                                    encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _run_one(self, action: dict) -> dict:
        if self.runner is not None:
            outcome = self.runner(action)
        elif action.get("target") == "linux":
            outcome = _default_linux_runner(action)
        else:
            return {"ok": False, "status": "skipped-no-runner",
                    "output": f"no runner configured for target "
                              f"{action.get('target')!r} (inject SSH/MikroTik runner)"}
        if isinstance(outcome, dict):
            ok = bool(outcome.get("ok", outcome.get("exit_code", 1) == 0))
            output = outcome.get("output") or outcome.get("stdout") or ""
            if outcome.get("stderr"):
                output = (output + "\n" + outcome["stderr"]).strip()
        else:
            ok, output = True, str(outcome)
        return {"ok": ok, "status": "executed" if ok else "failed",
                "output": str(output)[:2000]}

    def execute(self, fault: str, actions: list[dict] | None = None) -> list[dict]:
        if actions is None:
            actions = PLAYBOOK.get(fault, [])
        results: list[dict] = []
        for action in actions:
            result = {"name": action.get("name"), "command": action.get("command"),
                      "target": action.get("target"),
                      "reversible": action.get("reversible", True),
                      "rollback": action.get("rollback")}
            allowed, reason = check_command(action.get("command", ""))
            if not allowed:
                result.update(status="rejected", ok=False,
                              output=f"blocked by safety policy: {reason}")
            elif self.mode == "dry-run":
                result.update(status="dry-run", ok=True,
                              output="dry-run: command not executed")
            elif self.mode == "approval" and not (
                    self.approval_callback and self.approval_callback(action)):
                result.update(status="pending-approval", ok=False,
                              output="awaiting operator approval; not executed")
            else:
                result.update(self._run_one(action))
            results.append(result)
            self._audit(fault, action, result)
        if self.verify_callback is not None and self.mode != "dry-run":
            try:
                verified = bool(self.verify_callback(fault, results))
                verify_result = {"name": "post-fix verification", "command": None,
                                 "target": None, "reversible": True,
                                 "rollback": None,
                                 "status": "verified" if verified else "verify-failed",
                                 "ok": verified,
                                 "output": "verify callback returned "
                                           f"{verified}"}
            except Exception as exc:  # verify must never crash the executor
                verify_result = {"name": "post-fix verification", "command": None,
                                 "target": None, "reversible": True,
                                 "rollback": None, "status": "verify-failed",
                                 "ok": False, "output": f"verify error: {exc}"}
            results.append(verify_result)
            self._audit(fault, {"name": "post-fix verification",
                                "command": None, "target": None}, verify_result)
        return results
