"""Fault diagnosis for NetSathi v2.0: keyword rules + inference backends.

NetSathi v2.0 — Develop and design: Shiboshree Roy

diagnose_rules(text) covers every fault slug with English / Bangla /
Banglish keyword patterns and returns playbook fixes.
diagnose(text, checkpoint_dir=None) tries the trained model bundle when a
checkpoint exists (lazily importing model.generate load_bundle /
generate_text and parsing FAULT:/FIX: lines); otherwise it falls back to
the rules. The "source" field is always honest: "model", "rules", or
"rules-fallback".
"""

from __future__ import annotations

import os
import re
import sys

try:
    from . import FAULTS
    from .playbook import PLAYBOOK
except ImportError:  # run as a loose module
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agent import FAULTS
    from agent.playbook import PLAYBOOK

__all__ = ["diagnose_rules", "diagnose", "RULES"]

# patterns: (regex, weight). Higher weight = more specific signal.
RULES: dict[str, dict] = {
    "pppoe_auth_failure": {
        "patterns": [
            (r"pppoe.*(auth|login|password|credential|691|rejected|failed)", 5),
            (r"(auth|login).*fail.*pppoe", 5),
            (r"pppoe (connect|dial).*(fail|error|hocche na|hoy na)", 4),
            (r"error 691", 5),
            (r"পিপিপিওই.*(লগইন|পাসওয়ার্ড|অথ)", 4),
            (r"pppoe.*(password vul|password wrong|login hocche na)", 4),
        ],
        "root_cause": "PPPoE credentials rejected: wrong/expired password, disabled secret, or profile/pool mismatch on the router.",
        "verify": "Client PPPoE session shows in /ppp active print and browses normally.",
    },
    "pppoe_server_down": {
        "patterns": [
            (r"pppoe server.*(down|off|disabled|not running|bondho)", 5),
            (r"no pppoe (server|concentrator|ac\b)", 5),
            (r"pppoe.*(server paowa|server pawa|discovery.*fail|padi.*no)", 4),
            (r"সব.*পিপিপিওই.*(বন্ধ|ডাউন)", 4),
            (r"all (pppoe )?clients? (offline|down|disconnected)", 3),
        ],
        "root_cause": "PPPoE server (AC) is disabled/down on the access interface, so discovery (PADI) gets no answer and no client can connect.",
        "verify": "/interface pppoe-server server print shows enabled and sessions return in /ppp active print.",
    },
    "dhcp_pool_exhausted": {
        "patterns": [
            (r"dhcp.*(pool.*(exhaust|full|empty|ses)|no (free )?address|offer.*fail)", 5),
            (r"pool.*exhaust", 5),
            (r"(ip|address) (paowa|pawa|pacche|passe) na.*(dhcp|pool)", 4),
            (r"dhcp.*(ip dicche na|address dicche na|pool sesh|pool ses)", 4),
            (r"ডিএইচসিপি.*(পুল|আইপি পাচ্ছে না)", 4),
            (r"169\.254\.", 3),
        ],
        "root_cause": "DHCP address pool is exhausted (too small, or long leases held by stale clients), so new clients get no IP.",
        "verify": "A new client receives a lease; /ip pool print shows free addresses.",
    },
    "nat_masquerade_missing": {
        "patterns": [
            (r"nat.*(masquerade.*(missing|nai|nei|gone)|missing|not working|kaj kore na)", 5),
            (r"masquerade.*(missing|nai|nei|rule nai)", 5),
            (r"lan.*(ping|reach).*gateway.*(no internet|internet nai|browse)", 3),
            (r"router theke ping (hoy|chole).*client.*internet (nai|hoy na)", 4),
            (r"ন্যাট.*(নাই|নেই|মিসিং)", 4),
        ],
        "root_cause": "No srcnat masquerade rule for the WAN interface: LAN traffic leaves with private IPs and replies never return.",
        "verify": "LAN client browses; NAT rule counters increase in /ip firewall nat print stats.",
    },
    "queue_bandwidth_saturation": {
        "patterns": [
            (r"queue.*(saturat|full|limit.*hit|max-limit)", 5),
            (r"bandwidth.*(saturat|full|ses|shesh)|link.*(saturat|full)", 4),
            (r"(net|internet|speed).*(slow|kom).*?(queue|limit|bandwidth full)", 3),
            (r"স্পিড.*(কম|স্লো).*(কিউ|ব্যান্ডউইডথ)", 3),
            (r"speed pacche na.*(full|limit)", 3),
        ],
        "root_cause": "A simple queue / parent queue is pinned at its max-limit, so traffic is throttled even though the uplink has capacity.",
        "verify": "/queue simple print stats shows rate below the new limit and client speed test improves.",
    },
    "hotspot_login_failure": {
        "patterns": [
            (r"hotspot.*(login|page|portal).*(fail|ashe na|ase na|hocche na|not (opening|loading|showing))", 5),
            (r"hotspot.*(login hocche na|page ashe na)", 5),
            (r"হটস্পট.*(লগইন|পেজ)", 4),
            (r"captive portal.*(not|fail|ashe na)", 4),
        ],
        "root_cause": "Hotspot login page/user failing: hotspot server or profile misconfigured, user disabled/expired, or walled-garden blocking the portal.",
        "verify": "Client is redirected to the login page and logs in; session appears in /ip hotspot active print.",
    },
    "radius_auth_failure": {
        "patterns": [
            (r"radius.*(auth|server|timeout|unreachable|fail|down|reject)", 5),
            (r"freeradius.*(down|fail|not running)", 5),
            (r"radius.*(kaj kore na|response nai|timeout hocche)", 4),
            (r"রেডিয়াস.*(ডাউন|ফেইল|কাজ করছে না)", 4),
        ],
        "root_cause": "RADIUS server unreachable or rejecting: service down, wrong shared secret, or UDP 1812/1813 blocked between router and server.",
        "verify": "Test user authenticates; router log shows RADIUS accept and session comes up.",
    },
    "interface_flapping": {
        "patterns": [
            (r"interface.*(flap|up.?down|link.*(drop|down.*up))", 5),
            (r"link (flapping|up down|bar bar (down|jacche|jasse))", 5),
            (r"port.*(bar bar|repeatedly).*(down|disconnect)", 4),
            (r"ইন্টারফেস.*(বারবার|আপ ডাউন)", 4),
            (r"ether\d+.*link (down|up).*(again|repeated|bar bar)", 4),
        ],
        "root_cause": "Physical link flapping: bad cable/connector, duplex/speed auto-negotiation mismatch, or failing port/SFP.",
        "verify": "Interface stays up for 30+ minutes with no new link-down log entries and error counters stable.",
    },
    "router_cpu_overload": {
        "patterns": [
            (r"(router|mikrotik).*cpu.*(100|high|overload|full|beshi)", 5),
            (r"cpu (load|usage).*(100%|high|overload)", 4),
            (r"রাউটার.*সিপিইউ.*(বেশি|ফুল|১০০)", 4),
            (r"cpu.*(100|full).*router", 4),
        ],
        "root_cause": "Router CPU saturated (firewall/queue rules, connection tracking, torch/sniffer, or traffic surge), causing latency and drops.",
        "verify": "/system resource print shows CPU back to normal range and ping latency stable.",
    },
    "router_memory_exhaustion": {
        "patterns": [
            (r"(router|mikrotik).*(memory|ram).*(full|exhaust|low|ses|shesh|kom)", 5),
            (r"out of memory.*router|router.*out of memory", 5),
            (r"রাউটার.*(মেমোরি|র‍্যাম).*(শেষ|ফুল|কম)", 4),
            (r"free memory.*(low|0|ses)", 3),
        ],
        "root_cause": "Router RAM exhausted (huge connection table, DNS cache, or memory leak in old firmware), causing reboots/failures.",
        "verify": "/system resource print shows healthy free memory over several hours.",
    },
    "dns_failure": {
        "patterns": [
            (r"dns.*(fail|not resolving|resolve.*(na|fail)|server.*down|kaj kore na)", 5),
            (r"(website|site).*(khule na|open hoy na).*(ping|ip).*(hoy|chole)", 4),
            (r"nslookup.*fail|name resolution.*fail", 5),
            (r"ডিএনএস.*(কাজ করছে না|ফেইল)", 4),
            (r"dns check failed|dns resolution failed", 5),
        ],
        "root_cause": "DNS resolution failing: wrong/unreachable DNS servers on router or client, or stale cache. IP connectivity itself is fine.",
        "verify": "dig/nslookup resolves names and websites open by hostname.",
    },
    "uplink_down": {
        "patterns": [
            (r"uplink.*(down|nai|gone|cut|fail)", 5),
            (r"(wan|gateway|upstream).*(down|unreachable|ping.*(fail|hoy na|ashe na))", 4),
            (r"gateway ping.*fail|ping.*gateway.*fail", 5),
            (r"(internet|net).*(nai|nei|gone|chole geche|chole gese).*(sob|all|shobar|sobar)", 3),
            (r"আপলিংক.*(ডাউন|নাই|বন্ধ)", 4),
            (r"main line.*(down|nai|cut)", 4),
        ],
        "root_cause": "Upstream/uplink down: WAN link, gateway, or provider side failure — local LAN is up but nothing leaves the network.",
        "verify": "Gateway and public IP ping succeed; default route active; clients browse.",
    },
    "ip_conflict": {
        "patterns": [
            (r"ip (address )?conflict", 5),
            (r"duplicate ip", 5),
            (r"same ip.*(two|2|duita|dui).*(device|pc|router)", 4),
            (r"আইপি.*(কনফ্লিক্ট|ডুপ্লিকেট)", 4),
            (r"ip conflict hocche", 5),
        ],
        "root_cause": "Two devices claim the same IP (static IP inside the DHCP pool, or a rogue device), so ARP flips between MACs.",
        "verify": "ARP table shows one stable MAC for the IP and both devices stay reachable.",
    },
    "arp_issue": [
        # placeholder replaced below (kept dict-shaped)
    ],
    "firewall_misconfig": {
        "patterns": [
            (r"firewall.*(block|rule.*(wrong|vul|misconfig)|misconfig|kaj kore na)", 5),
            (r"(port|service).*(blocked|block).*(firewall|rule)", 4),
            (r"ফায়ারওয়াল.*(ব্লক|ভুল)", 4),
            (r"firewall rule.*(block kore|atke)", 4),
        ],
        "root_cause": "A firewall filter rule is dropping legitimate traffic (wrong chain/order/matcher, or a missing established/related accept).",
        "verify": "Previously blocked traffic passes; rule counters show the intended matches only.",
    },
    "ntp_clock_drift": {
        "patterns": [
            (r"(ntp|clock|time).*(drift|wrong|vul|sync.*(fail|na|hocche na)|off by)", 5),
            (r"router.*(time|clock).*(wrong|vul|mile na)", 4),
            (r"সময়.*(ভুল|মিলছে না).*(রাউটার|সার্ভার)", 3),
            (r"certificate.*(expired|not yet valid).*(time|clock)", 3),
        ],
        "root_cause": "Clock drift: NTP client disabled or unreachable, breaking logs, certificates, and time-based rules.",
        "verify": "/system clock print matches real time and NTP shows synchronized.",
    },
    "firmware_bug": {
        "patterns": [
            (r"firmware.*(bug|issue|problem|old|update.*lagbe)", 5),
            (r"routeros.*(bug|crash|reboot.*itself|nije nije restart)", 4),
            (r"ফার্মওয়্যার.*(বাগ|আপডেট)", 4),
            (r"known bug.*(router|firmware|routeros)", 4),
        ],
        "root_cause": "Known/ suspected RouterOS firmware bug (crashes, leaks, feature misbehaviour) fixed in a newer release.",
        "verify": "After the maintenance-window upgrade, version is current and the symptom does not recur.",
    },
    "nginx_down": {
        "patterns": [
            (r"nginx.*(down|fail|not running|502|503|start hocche na|bondho)", 5),
            (r"502 bad gateway", 4),
            (r"এনজিনএক্স.*(ডাউন|বন্ধ)", 4),
            (r"website.*(down|khule na).*(nginx|502|503)", 3),
        ],
        "root_cause": "Nginx down or failing to start (config error, port taken, or upstream dead giving 502).",
        "verify": "systemctl status nginx active, nginx -t clean, site returns HTTP 200.",
    },
    "apache_down": {
        "patterns": [
            (r"apache.*(down|fail|not running|start hocche na|bondho)", 5),
            (r"httpd.*(down|fail|not running)", 5),
            (r"অ্যাপাচি.*(ডাউন|বন্ধ)", 4),
        ],
        "root_cause": "Apache down or failing to start (config error, port conflict, or exhausted workers).",
        "verify": "systemctl status apache2 active, apachectl configtest OK, site returns HTTP 200.",
    },
    "disk_full": {
        "patterns": [
            (r"disk.*(full|100%|space.*(nai|ses|shesh|gone))", 5),
            (r"no space left on device", 5),
            (r"storage.*(full|ses)|hard ?disk.*full", 4),
            (r"ডিস্ক.*(ফুল|শেষ|জায়গা নাই)", 4),
            (r"disk full hoye geche", 5),
        ],
        "root_cause": "Disk full (logs, backups, or database growth), so services cannot write and start failing.",
        "verify": "df -h shows comfortable free space and services write logs normally.",
    },
    "mysql_down": {
        "patterns": [
            (r"(mysql|mariadb).*(down|fail|not running|connect.*(fail|hoy na)|bondho)", 5),
            (r"database.*(connection.*(fail|refused)|down|connect hocche na)", 4),
            (r"মাইএসকিউএল.*(ডাউন|বন্ধ)", 4),
            (r"can't connect to.*mysql", 5),
        ],
        "root_cause": "MySQL/MariaDB down or refusing connections (service crash, disk full, corrupted table, or max connections).",
        "verify": "mysqladmin ping answers and the application connects to the database.",
    },
    "high_load_linux": {
        "patterns": [
            (r"(linux|server).*(load.*(high|beshi)|high load|slow.*load)", 5),
            (r"load average.*(high|\d{2,})", 4),
            (r"সার্ভার.*(লোড বেশি|স্লো)", 3),
            (r"server.*(hang|slow).*(cpu|load|process)", 3),
        ],
        "root_cause": "Linux server overloaded: runaway process, memory pressure/swap, or I/O wait driving load average far above CPU count.",
        "verify": "uptime load averages fall near/below CPU count and response times recover.",
    },
    "port_conflict": {
        "patterns": [
            (r"port.*(conflict|already in use|taken|busy|use hocche)", 5),
            (r"address already in use", 5),
            (r"bind.*(fail|error).*(port|address)", 4),
            (r"পোর্ট.*(ব্যস্ত|কনফ্লিক্ট)", 4),
        ],
        "root_cause": "Another process already holds the TCP/UDP port the service wants to bind, so it cannot start.",
        "verify": "ss -tlnp shows the intended service listening on the port and it starts cleanly.",
    },
    "wifi_channel_interference": {
        "patterns": [
            (r"wifi.*(channel.*(interference|overlap|busy|jam)|interference)", 5),
            (r"(2\.4|channel).*(interference|overlap).*(wifi|ap)", 4),
            (r"ওয়াইফাই.*(চ্যানেল|ইন্টারফেয়ারেন্স)", 4),
            (r"wifi.*(slow|drop).*(channel|pasher router|neighbour|neighbor)", 3),
        ],
        "root_cause": "Neighbouring APs on overlapping 2.4GHz channels cause interference, retries, and slow/unstable WiFi.",
        "verify": "After moving to a clean channel (1/6/11), client throughput and stability improve.",
    },
    "wifi_weak_signal": {
        "patterns": [
            (r"wifi.*(signal.*(weak|kom|low|poor)|weak signal|range.*(kom|pay na))", 5),
            (r"signal.*(weak|kom).*(wifi|room|dur)", 4),
            (r"ওয়াইফাই.*(সিগন্যাল.*(কম|দুর্বল)|রেঞ্জ পায় না)", 4),
            (r"wifi.*(dur theke|room e).*(pay na|ase na|signal nai)", 4),
        ],
        "root_cause": "Weak WiFi signal at the client (distance, walls, AP placement/power, or band choice), causing low rates and drops.",
        "verify": "Registration table shows improved signal (ideally better than -70 dBm) and stable connection.",
    },
    "wifi_client_storm": {
        "patterns": [
            (r"wifi.*(client storm|too many clients|onek client|client.*(beshi|overload))", 5),
            (r"(ap|access point).*(overload|full|client.*beshi)", 4),
            (r"ওয়াইফাই.*(অনেক ক্লায়েন্ট|ক্লায়েন্ট বেশি)", 4),
            (r"hotspot.*(onek user|too many user).*(slow|down|hang)", 3),
        ],
        "root_cause": "Too many clients associated to one AP (client storm): airtime contention, broadcast load, and DHCP pressure degrade everyone.",
        "verify": "Client count per AP is sane, DHCP pool has headroom, latency normalises.",
    },
    "fiber_signal_loss": {
        "patterns": [
            (r"fiber.*(signal.*(loss|low|kom|weak)|cut|loss|rx.*(low|-3\d))", 5),
            (r"(sfp|optical).*(signal|power).*(low|kom|loss|-3\d)", 5),
            (r"ফাইবার.*(সিগন্যাল.*(কম|নাই)|কাটা)", 4),
            (r"fiber.*(signal nai|light nai|los|red light)", 4),
            (r"\blos\b.*(fiber|onu|ont)", 4),
        ],
        "root_cause": "Fiber optical loss too high: dirty/damaged connector, bent or cut fiber, bad patch cord, or failing SFP/ONU (RX power below threshold).",
        "verify": "SFP monitor RX power back in range (roughly -8 to -24 dBm) and link stable with no errors.",
    },
}

# arp_issue defined separately to keep the table above readable.
RULES["arp_issue"] = {
    "patterns": [
        (r"arp.*(issue|problem|fail|table.*(empty|wrong)|kaj kore na|reply.*(na|nai))", 5),
        (r"(host|device).*(ping.*(hoy na|fail)).*(same (lan|subnet)|arp)", 3),
        (r"এআরপি.*(সমস্যা|কাজ করছে না)", 4),
        (r"mac.*(paowa|pawa) jacche na.*arp", 3),
    ],
    "root_cause": "ARP not resolving: interface ARP mode changed (reply-only/disabled), stale/wrong static entries, or L2 isolation between hosts.",
    "verify": "/ip arp print shows the host MAC learned and ping to the host succeeds.",
}

_COMPILED = {
    fault: [(re.compile(p, re.IGNORECASE), w) for p, w in rule["patterns"]]
    for fault, rule in RULES.items()
}


def diagnose_rules(text: str) -> dict:
    """Keyword rule diagnosis. Always returns a fault slug; unknown text
    falls back to uplink_down at low confidence (most common ISP outage)
    rather than pretending certainty."""
    text = (text or "").strip()
    scores: dict[str, int] = {}
    for fault, patterns in _COMPILED.items():
        score = sum(w for pattern, w in patterns if pattern.search(text))
        if score:
            scores[fault] = score
    if not scores:
        fault, confidence = "uplink_down", 0.25
    else:
        fault = max(scores, key=lambda f: (scores[f], -FAULTS.index(f)))
        top = scores[fault]
        second = max((s for f, s in scores.items() if f != fault), default=0)
        confidence = round(min(0.95, 0.45 + 0.09 * top + 0.04 * (top - second)), 2)
    rule = RULES[fault]
    return {
        "fault": fault,
        "confidence": confidence,
        "root_cause": rule["root_cause"],
        "fix": [a["command"] for a in PLAYBOOK.get(fault, [])],
        "verify": rule["verify"],
        "source": "rules",
        "backend": "rules",
        "backend_detail": "keyword rule engine",
    }


# --------------------------------------------------------------------------
# Model diagnosis via agent.inference (GGUF / PyTorch bundle / rules)
# --------------------------------------------------------------------------

def diagnose(text: str, checkpoint_dir: str | None = None,
             gguf_path: str | None = None,
             inference_backend: str = "auto", engine=None) -> dict:
    """Diagnose via the inference backend abstraction (agent.inference).

    The result always carries honest labels: `source` is "model" only when
    a model actually answered, "rules" when rules were forced, and
    "rules-fallback" when a model was wanted but unavailable/unparseable.
    `backend` names the exact backend (gguf-llama-cpp / pytorch-bundle /
    rules) and `backend_detail` explains the selection.
    """
    if engine is None:
        try:
            from .inference import get_engine
        except ImportError:
            from agent.inference import get_engine
        engine = get_engine(checkpoint_dir=checkpoint_dir,
                            gguf_path=gguf_path,
                            preference=inference_backend)
    return engine.diagnose(text)
