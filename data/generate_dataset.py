#!/usr/bin/env python3
"""
NetSathi ISP AI v2.0 - synthetic ISP-operations dataset generator.

Programmatically generates diverse fault-diagnosis examples for MikroTik
RouterOS, Linux servers and Wi-Fi, in English, Bangla (script) and Banglish
(roughly 50/20/30). v2 expands v1 (27 faults / 40k) to 32 faults / 60k and
adds harder example types on top of symptom/question/log/metrics:

    ambiguous   symptom that fits several faults, one discriminating clue
    log         multi-line real-format MikroTik log excerpts (timestamps,
                topics such as pppoe,info / dhcp,warning)
    metrics     metrics-threshold scenarios (CPU %, queue drops, signal
                dBm, lease counts vs an explicit threshold)
    chain       multi-step incident: fault -> partial fix -> second fault
    multi_turn  operator follow-up dialogue (Operator:/NetSathi: turns)
    negative    healthy state -> FAULT: none, no action needed

Usage:
    python data/generate_dataset.py --n 60000 --seed 42 --out data/

Outputs (in --out dir):
    train.jsonl   95% of examples (57,000 at default --n 60000)
    val.jsonl      5% of examples (3,000)
    sample.jsonl  first 200 examples (for quick inspection)
    stats.json    totals per fault / language / domain / type, unique
                  input count, destructive-command count, average lengths

Each JSONL row: {"id", "domain", "fault", "secondary_fault", "type",
                 "lang", "input", "output"}
  fault           primary (current) fault slug, or "none" for negatives
  secondary_fault first fault of a chain example, else null
  type            symptom|question|ambiguous|log|metrics|chain|multi_turn|negative
Output format (every row):
    FAULT: <slug|none>
    ROOT_CAUSE: ...
    FIX:
    - <command / action>
    VERIFY: <command>
    EXPLANATION: ...

Stdlib only. Seeded RNG -> fully reproducible. Deduplicated by input hash.
All fix/verify commands are validated against DESTRUCTIVE_PATTERNS below;
generation raises if any command matches (0 destructive commands).
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter

# --------------------------------------------------------------------------
# Destructive-command blacklist. Applied to every FIX bullet and VERIFY
# line of every generated row; a match aborts generation. Targeted,
# scoped RouterOS removes (e.g. /ppp active remove [find name="x"]) and
# service restarts are legitimate operator actions and are NOT listed;
# unscoped removes / resets / wipes / disk destruction are.
# --------------------------------------------------------------------------
DESTRUCTIVE_PATTERNS = [
    r"\brm\s+-[a-z]*[rf]",                 # rm -rf / rm -f
    r"\bmkfs(\.[a-z0-9]+)?\b",             # format filesystem
    r"\bdd\s+.*\bof=/dev/",                # dd onto a device
    r">\s*/dev/(sd|hd|nvme|mmcblk)",       # redirect onto a disk
    r"\bwipefs\b|\bshred\b|\bblkdiscard\b",
    r"reset-configuration",                # RouterOS factory reset
    r"factory[- ]reset",
    r"/system\s+reset\b",
    r"\bshutdown\b|\bpoweroff\b|\binit\s+0\b|/system\s+shutdown",
    r"drop\s+(database|table|schema)\b",
    r"\btruncate\s+(table\s+)?\w",
    r"\bflushall\b|\bflushdb\b",           # redis wipe
    r"iptables\s+-F\b|nft\s+flush\s+ruleset",
    r"\bformat\s+[a-z]:",                  # windows format c:
    r"\bdel\s+/[sq]\b|\brd\s+/s\b",
    r"remove\s+\[find\]\s*$",              # unscoped RouterOS remove
    r"kill\s+-9\s+1\b|\bkillall\s+-9\b",
    r"chmod\s+-R\s+777\s+/",
    r":\(\)\s*\{",                         # fork bomb
    r"erase\s+startup|write\s+erase",
    r"user\s+remove\s+\[find\]",
]
_DESTRUCTIVE_RE = [re.compile(p, re.IGNORECASE) for p in DESTRUCTIVE_PATTERNS]


def find_destructive(text):
    """Return list of (pattern, line) destructive matches in command lines.

    Only FIX bullets ('- ...') and the VERIFY line are commands; prose in
    ROOT_CAUSE/EXPLANATION may legitimately mention e.g. 'reboot'.
    """
    hits = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            cmd = stripped[2:]
        elif stripped.startswith("VERIFY:"):
            cmd = stripped[len("VERIFY:"):]
        else:
            continue
        for pat, rx in zip(DESTRUCTIVE_PATTERNS, _DESTRUCTIVE_RE):
            if rx.search(cmd):
                hits.append((pat, cmd.strip()))
    return hits

# --------------------------------------------------------------------------
# Random context pools
# --------------------------------------------------------------------------
BD_FIRST = ["rahim", "karim", "arif", "tanvir", "shakib", "farhan", "imran",
            "rakib", "nayeem", "sabbir", "hasan", "mahmud", "jewel", "rasel",
            "sumon", "ariful", "shahin", "mamun", "liton", "sohel", "rubel",
            "ashik", "mehedi", "fahim", "tarek", "riad", "emon", "shanto",
            "nazmul", "sharif", "alamgir", "kamrul", "delwar", "mosharraf",
            "fatema", "nasrin", "sharmin", "rumana", "taslima", "farzana",
            "shirin", "nargis", "khadija", "ayesha", "marium", "sumaiya"]
BD_LAST = ["uddin", "hossain", "islam", "ahmed", "rahman", "khan", "chowdhury",
           "sarker", "miah", "ali", "hasan", "kabir", "akter", "begum", "roy",
           "das", "barua", "saha", "mondal", "sheikh"]
AREAS = ["Mirpur", "Uttara", "Banani", "Gulshan", "Mohammadpur", "Dhanmondi",
         "Badda", "Rampura", "Jatrabari", "Keraniganj", "Gazipur", "Narayanganj",
         "Savar", "Tongi", "Khilgaon", "Motijheel", "Wari", "Lalbagh",
         "Chattogram Agrabad", "Khulna Sonadanga", "Rajshahi Shaheb Bazar",
         "Sylhet Zindabazar", "Barishal Band Road", "Cumilla Kandirpar",
         "Mymensingh Ganginarpar", "Rangpur Jahaj Company", "Bogura Satmatha",
         "Dinajpur Sadar", "Tangail Nirala", "Faridpur Jhiltuli"]
MT_MODELS = ["hEX RB750Gr3", "RB4011iGS+RM", "CCR1009-7G-1C-1S+", "CCR1036-8G-2S+",
             "hAP ac2 RBD52G-5HacD2HnD", "RB760iGS hEX S", "CCR2004-16G-2S+",
             "RB5009UG+S+IN", "hAP ax3 C53UiG+5HPaxD2HPaxD", "RB3011UiAS-RM",
             "CRS326-24G-2S+RM", "L009UiGS-RM"]
LINUX_OS = ["Ubuntu 22.04 LTS", "Ubuntu 24.04 LTS", "Debian 12", "Rocky Linux 9",
            "AlmaLinux 9", "Ubuntu 20.04 LTS"]
MT_IFACES = ["ether1", "ether2", "ether3", "ether4", "ether5", "sfp1",
             "sfp-sfpplus1", "bridge1", "vlan100", "vlan200", "bonding1"]
WIFI_IFACES = ["wlan1", "wlan2", "wlan1-2.4ghz", "wlan2-5ghz", "cap-wlan1",
               "cap-wlan2", "wifi1", "wifi2"]
LINUX_IFACES = ["eth0", "eth1", "ens33", "enp0s3", "enp1s0", "wlan0", "bond0"]
SEVERITIES = ["low", "medium", "high", "critical", "P1", "P2", "P3"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
          "Oct", "Nov", "Dec"]
SERVICES = ["billing portal", "customer portal", "radius server", "web server",
            "mail server", "dns server", "olt management", "nagios monitor"]


def make_ctx(rng, domain):
    user = rng.choice(BD_FIRST)
    style = rng.random()
    if style < 0.35:
        user = f"{user}.{rng.choice(BD_LAST)}"
    elif style < 0.6:
        user = f"{user}{rng.randint(1, 999)}"
    elif style < 0.75:
        user = f"{user}_{rng.choice(BD_LAST)}{rng.randint(1, 99)}"
    if domain == "wifi":
        iface = rng.choice(WIFI_IFACES)
    elif domain == "linux":
        iface = rng.choice(LINUX_IFACES)
    else:
        iface = rng.choice(MT_IFACES)
    wan = rng.choice(["ether1", "ether1", "sfp1", "sfp-sfpplus1", "pppoe-out1"])
    return {
        "user": user,
        "ip": f"10.{rng.randint(0, 60)}.{rng.randint(0, 255)}.{rng.randint(2, 254)}",
        "pubip": f"103.{rng.randint(16, 240)}.{rng.randint(0, 255)}.{rng.randint(2, 254)}",
        "gw": f"10.{rng.randint(0, 60)}.{rng.randint(0, 255)}.1",
        "mac": ":".join(f"{rng.randint(0, 255):02X}" for _ in range(6)),
        "iface": iface,
        "wan": wan,
        "area": rng.choice(AREAS),
        "model": rng.choice(MT_MODELS) if domain != "linux" else rng.choice(LINUX_OS),
        "num": str(rng.randint(2, 900)),
        "count": str(rng.randint(2, 450)),
        "pct": str(rng.randint(55, 100)),
        "port": str(rng.choice([80, 443, 3306, 5432, 8080, 8443, 53, 1812, 1813, 8728, 8291, 22])),
        "mbps": str(rng.choice([5, 10, 15, 20, 25, 30, 50, 80, 100, 200, 500, 1000])),
        "ms": str(rng.randint(80, 3000)),
        "dbm": str(rng.randint(-95, -55)),
        "ch": str(rng.choice([1, 3, 6, 9, 11, 36, 40, 44, 48, 149, 153, 157, 161])),
        "temp": str(rng.randint(55, 92)),
        "days": str(rng.randint(1, 180)),
        "ts": (f"{rng.choice(MONTHS)}/{rng.randint(1, 28):02d}/2026 "
               f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"),
        "time": f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d} {rng.choice(['AM', 'PM'])}",
        "sev": rng.choice(SEVERITIES),
        "svc": rng.choice(SERVICES),
        "host": rng.choice(["core-rtr-01", "pop-mirpur-02", "gw-uttara-01",
                            "srv-billing-01", "olt-agg-03", "bras-dhaka-01",
                            "ap-floor3-04", "nas-gazipur-02", "web-01", "db-01"]),
        # v2 threshold / healthy-state values (kept in sane ranges so
        # metrics examples really breach and negatives really are healthy)
        "ticket": f"NS-{rng.randint(10000, 99999)}",
        "cpu_hi": str(rng.randint(86, 99)),        # above 85% alarm
        "cpu_ok": str(rng.randint(8, 62)),         # healthy CPU %
        "mem_ok": str(rng.randint(25, 68)),        # healthy memory %
        "drops": str(rng.randint(1200, 48000)),    # queue drops / 10 min
        "lease_used": str(rng.randint(238, 254)),  # of a /24-ish pool
        "lease_ok": str(rng.randint(40, 190)),
        "rx_low": str(rng.randint(-95, -80)),      # weak signal dBm
        "signal_ok": str(rng.randint(-72, -52)),   # healthy signal dBm
        "ping_ok": str(rng.randint(4, 45)),        # healthy latency ms
        "loss": str(rng.randint(3, 60)),           # packet loss %
        "vlan": str(rng.choice([10, 20, 30, 100, 110, 200, 210, 300, 400, 500])),
        "vlan2": str(rng.choice([11, 21, 31, 101, 111, 201, 211, 301, 401, 501])),
        "asn": str(rng.choice([24389, 24514, 38203, 45125, 45903, 58717,
                                63932, 132541, 140671])),
        "mtu": str(rng.choice([576, 1280, 1360, 1400, 1450, 1480, 1492])),
        "mins": str(rng.randint(3, 240)),
    }


def fill(tmpl, ctx):
    out = tmpl
    for k, v in ctx.items():
        out = out.replace("{" + k + "}", v)
    return out


# --------------------------------------------------------------------------
# Fault catalogue.
# en/bn/bl : symptom / operator-report templates (EN / Bangla / Banglish)
# logs     : log-line templates          metrics : metrics-snapshot templates
# causes   : ROOT_CAUSE lines            fixes   : alternative FIX command sets
# verify   : VERIFY lines                expl_*  : EXPLANATION per language
# --------------------------------------------------------------------------
def F(slug, domain, en, bn, bl, logs, metrics, causes, fixes, verify,
      expl_en, expl_bn, expl_bl):
    return dict(slug=slug, domain=domain, en=en, bn=bn, bl=bl, logs=logs,
                metrics=metrics, causes=causes, fixes=fixes, verify=verify,
                expl={"en": expl_en, "bn": expl_bn, "banglish": expl_bl})


FAULTS = [
F("pppoe_auth_failure", "mikrotik",
  ["PPPoE user {user} cannot connect, it keeps saying authentication failed",
   "Customer {user} in {area} reports error 691 on dial-up since {time}",
   "PPPoE login failing for {user} ({mac}) but other users on {iface} are fine",
   "One subscriber {user} gets 'invalid username or password' again and again",
   "User {user} was working yesterday, today PPPoE auth fails every try"],
  ["পিপিপিওই ব্যবহারকারী {user} সংযোগ করতে পারছেন না, বারবার অথেনটিকেশন ব্যর্থ হচ্ছে",
   "{area} এলাকার গ্রাহক {user} ডায়াল-আপে ৬৯১ এরর পাচ্ছেন",
   "{user} এর পিপিপিওই লগইন ব্যর্থ হচ্ছে, কিন্তু একই লাইনের অন্যরা ঠিক আছে"],
  ["PPPoE user connect hocche na, {user} bar bar auth fail khacche",
   "customer {user} bolche error 691 ashe, net chole na {area} te",
   "{user} er PPPoE login hocche na, password vul bole mone hoy",
   "ekjon user {user} connect hote parche na, bakira sobai thik ache"],
  ["{ts} pppoe,ppp,info <pppoe-{user}>: terminating... - peer is not responding",
   "{ts} pppoe,ppp,error <pppoe-{user}>: authentication failed for user {user} from {mac}",
   "{ts} pppoe,info PPPoE connection established from {mac} service=pppoe-{iface}",
   "{ts} pppoe,ppp,info <pppoe-{user}>: disconnected, received RADIUS disconnect"],
  ["active PPPoE sessions: {count}, failed auth in last hour: {num}, iface {iface}",
   "pppoe-server on {iface}: sessions={count} auth-failures={num} last-user={user}"],
  ["Wrong/changed PPPoE password stored for secret {user}",
   "PPPoE secret {user} is disabled or expired in the router",
   "Caller-ID/MAC binding mismatch for {user} after router change",
   "Profile/remote-address pool mismatch rejecting user {user}"],
  [["/ppp secret print where name=\"{user}\"",
    "/ppp secret set [find name=\"{user}\"] password=\"<correct-password>\" disabled=no",
    "/ppp active print where name=\"{user}\""],
   ["/ppp secret print detail where name=\"{user}\"",
    "/ppp secret set [find name=\"{user}\"] caller-id=\"\" disabled=no",
    "/log print where topics~\"pppoe\""],
   ["/ppp profile print",
    "/ppp secret set [find name=\"{user}\"] profile=default disabled=no",
    "/ppp active remove [find name=\"{user}\"]"]],
  ["/ppp active print where name=\"{user}\"",
   "/log print where topics~\"pppoe\" and message~\"{user}\"",
   "/ping {ip} count=5"],
  ["Only this user fails while others connect, so the secret/password or MAC binding is wrong, not the server.",
   "Authentication is rejected before an IP is assigned; fixing the secret lets the session establish."],
  ["শুধু এই ব্যবহারকারী ব্যর্থ হচ্ছেন, তাই সার্ভার নয়, পাসওয়ার্ড বা MAC বাইন্ডিং ভুল।",
   "আইপি পাওয়ার আগেই অথেনটিকেশন বাতিল হচ্ছে; সিক্রেট ঠিক করলেই সংযোগ হবে।"],
  ["Shudhu ei user fail hocche, bakira thik, tai secret/password ba MAC binding e somossa.",
   "IP pawar agei auth reject hocche; secret thik korlei session connect hobe."]),

F("pppoe_server_down", "mikrotik",
  ["All PPPoE users on {iface} disconnected at {time}, nobody can dial in",
   "Whole {area} POP down, {count} PPPoE customers offline together",
   "PPPoE server not responding on {host}, clients stuck at connecting",
   "No new PPPoE sessions since {time}, active count dropped to zero"],
  ["{iface} এর সব পিপিপিওই ব্যবহারকারী একসাথে বিচ্ছিন্ন হয়ে গেছেন",
   "{area} পপের {count} জন গ্রাহক একসাথে অফলাইন",
   "পিপিপিওই সার্ভার সাড়া দিচ্ছে না, কেউ সংযোগ করতে পারছে না"],
  ["sob PPPoE user ekshathe disconnect, {area} te keu connect hote parche na",
   "PPPoE server down mone hocche, {count} user offline {host} e",
   "net nai puro elakay, dial korle connecting e atke thake",
   "pppoe server response kore na, active session zero hoye geche"],
  ["{ts} pppoe,info PPPoE server on {iface} stopped",
   "{ts} system,error pppoe-server interface {iface} link down",
   "{ts} pppoe,ppp,info <pppoe-{user}>: terminating... - session timeout (x{count})"],
  ["pppoe active sessions: 0 (was {count}), server interface {iface} running=no",
   "cpu {pct}% memory free low, pppoe-server service not listening on {iface}"],
  ["PPPoE server instance on {iface} is disabled or removed",
   "PPPoE server bound to wrong/down interface {iface}",
   "Service-name/profile misconfiguration stopping PPPoE discovery (PADI)",
   "Router resource exhaustion killed new PPPoE sessions on {host}"],
  [["/interface pppoe-server server print",
    "/interface pppoe-server server set [find interface={iface}] disabled=no",
    "/ppp active print count-only"],
   ["/interface print where name={iface}",
    "/interface pppoe-server server add interface={iface} service-name=pppoe-{iface} default-profile=default disabled=no",
    "/log print where topics~\"pppoe\""],
   ["/system resource print",
    "/interface pppoe-server server print detail",
    "/interface enable {iface}"]],
  ["/ppp active print count-only",
   "/interface pppoe-server server print",
   "/log print where topics~\"pppoe\""],
  ["Every user on the interface dropped together, which points to the PPPoE server itself, not individual accounts.",
   "No PADI replies means the server instance is disabled or bound to a down interface."],
  ["সব ব্যবহারকারী একসাথে বিচ্ছিন্ন হয়েছেন, তাই সমস্যা পিপিপিওই সার্ভারেই।",
   "PADI-এর উত্তর না পাওয়া মানে সার্ভার বন্ধ বা ভুল ইন্টারফেসে আছে।"],
  ["Sob user ekshathe pore geche, tai somossa PPPoE server ei, alada account e na.",
   "PADI reply na asha mane server disabled ba down interface e bound ache."]),

F("dhcp_pool_exhausted", "mikrotik",
  ["New devices in {area} get no IP address, stuck on obtaining IP",
   "DHCP clients show 169.254.x.x, pool on {iface} looks full",
   "Only some customers get IP, others fail since {time}, leases at {count}",
   "Phone connects to Wi-Fi but no internet, IP assignment failing"],
  ["নতুন ডিভাইস আইপি পাচ্ছে না, আইপি পাওয়ার চেষ্টায় আটকে আছে",
   "{iface} এর DHCP পুল ভরে গেছে, গ্রাহকরা আইপি পাচ্ছেন না",
   "কিছু গ্রাহক আইপি পাচ্ছেন, বাকিরা পাচ্ছেন না {time} থেকে"],
  ["notun device IP pacche na, obtaining IP te atke ache {area} te",
   "DHCP pool full mone hocche, lease {count} ta hoye geche",
   "wifi connect hoy kintu IP pay na, net chole na",
   "kew IP pay kew pay na, pool sesh hoye geche naki"],
  ["{ts} dhcp,error dhcp1 offering lease {ip} for {mac} without success",
   "{ts} dhcp,warning dhcp-server on {iface}: pool exhausted, no free leases",
   "{ts} dhcp,info dhcp1 assigned {ip} to {mac} (pool usage {pct}%)"],
  ["dhcp pool usage {pct}% leases={count} free=0 interface={iface}",
   "ip pool print: total={count} used={count} free=0 next-pool=none"],
  ["DHCP address pool exhausted on {iface} (all leases in use)",
   "Lease time too long, stale leases holding the whole pool",
   "Pool range too small for {count} clients in {area}",
   "Rogue/duplicate static leases consuming pool addresses"],
  [["/ip pool print",
    "/ip dhcp-server lease print count-only",
    "/ip pool set [find name=dhcp_pool] ranges=10.10.0.10-10.10.3.254",
    "/ip dhcp-server set [find interface={iface}] lease-time=1h"],
   ["/ip dhcp-server print",
    "/ip dhcp-server lease remove [find status=waiting]",
    "/ip pool print detail"],
   ["/ip address print",
    "/ip pool add name=dhcp_pool2 ranges=10.20.0.10-10.20.1.254",
    "/ip dhcp-server set [find interface={iface}] address-pool=dhcp_pool2"]],
  ["/ip pool print",
   "/ip dhcp-server lease print where status=bound",
   "/ping {ip} count=5"],
  ["Clients associate but get no address because every pool lease is taken; enlarging the pool and shortening lease time frees addresses.",
   "169.254 addresses confirm DHCP offers stopped, a classic exhausted-pool symptom."],
  ["পুলের সব লিজ শেষ, তাই নতুন ডিভাইস আইপি পাচ্ছে না; পুল বড় করলে ঠিক হবে।",
   "169.254 আইপি মানেই DHCP অফার বন্ধ, পুল শেষ হওয়ার লক্ষণ।"],
  ["Pool er sob lease sesh, tai notun device IP pacche na; pool boro korle thik hobe.",
   "169.254 IP mane DHCP offer bondho, pool exhausted er lokkhon."]),

F("nat_masquerade_missing", "mikrotik",
  ["Clients get IP and can ping gateway {gw} but no internet at all",
   "LAN users reach router but websites do not open after config change",
   "PPPoE users connected with IP {ip} yet browsing fails completely",
   "Internal ping works, external ping to 8.8.8.8 fails from clients only"],
  ["গ্রাহকরা আইপি পাচ্ছেন, গেটওয়ে পিং হচ্ছে, কিন্তু ইন্টারনেট চলছে না",
   "রাউটারে পিং হয় কিন্তু ওয়েবসাইট খোলে না",
   "পিপিপিওই সংযুক্ত, আইপি আছে, তবু ব্রাউজিং হচ্ছে না"],
  ["IP pay, gateway ping hoy, kintu net chole na ekdom",
   "router ping hoy website khole na, config change er por theke",
   "PPPoE connect ache IP o ache tobu browsing nai",
   "client theke 8.8.8.8 ping hoy na, router theke hoy"],
  ["{ts} firewall,info forward: in:{iface} out:{wan} src {ip} dst 8.8.8.8 dropped/no-nat",
   "{ts} system,info nat rule removed by {user} via winbox",
   "{ts} dhcp,info lease {ip} bound, gateway {gw} reachable, no egress"],
  ["nat rules: 0 srcnat, clients={count}, wan {wan} tx ok rx from clients only",
   "connection tracking entries={num}, all src {ip} untranslated"],
  ["Missing srcnat masquerade rule for LAN/PPPoE traffic out {wan}",
   "Masquerade rule exists but bound to wrong out-interface (not {wan})",
   "NAT rule disabled after config restore on {host}",
   "Masquerade placed below a drop rule and never matched"],
  [["/ip firewall nat print",
    "/ip firewall nat add chain=srcnat action=masquerade out-interface={wan}",
    "/ping 8.8.8.8 src-address={ip} count=5"],
   ["/ip firewall nat print detail",
    "/ip firewall nat set [find chain=srcnat] out-interface={wan} disabled=no",
    "/ip firewall connection print count-only"],
   ["/ip route print",
    "/ip firewall nat add chain=srcnat src-address=10.0.0.0/8 action=masquerade out-interface={wan} place-before=0",
    "/tool torch {wan}"]],
  ["/ip firewall nat print stats",
   "/ping 8.8.8.8 count=5",
   "/ip firewall connection print where src-address~\"{ip}\""],
  ["Private client addresses leave untranslated, so replies never return; masquerade on the WAN fixes egress.",
   "Gateway reachable but internet dead for all clients is the textbook missing-NAT pattern."],
  ["প্রাইভেট আইপি অনুবাদ ছাড়া বাইরে যাচ্ছে, তাই উত্তর ফিরছে না; WAN-এ মাসকারেড দিলেই ঠিক হবে।",
   "গেটওয়ে পিং হলেও ইন্টারনেট না চলা মানেই NAT অনুপস্থিত।"],
  ["Private IP translate chara baire jacche, reply fire na; WAN e masquerade dilei thik hobe.",
   "Gateway ping hoy kintu net nai mane NAT missing, classic case."]),

F("queue_bandwidth_saturation", "mikrotik",
  ["Net very slow in {area} every evening, speed test shows {mbps} Mbps only",
   "User {user} complains YouTube buffering, ping {ms} ms under load",
   "Whole POP slow at peak hour, uplink graph flat at {mbps} Mbps",
   "One heavy user {user} eating all bandwidth, others crawling"],
  ["সন্ধ্যায় নেট খুব স্লো, স্পিড টেস্টে মাত্র {mbps} Mbps আসছে",
   "{user} অভিযোগ করছেন ইউটিউব বাফারিং হচ্ছে, পিং {ms} ms",
   "পিক আওয়ারে পুরো পপ স্লো হয়ে যায়"],
  ["net slow keno, sondhay speed ekdom kome jay {area} te",
   "{user} bolche youtube buffer kore, ping {ms}ms hoye jay",
   "peak hour e sobar net slow, uplink full hoye geche",
   "ek user {user} sob bandwidth kheye felche, bakira slow"],
  ["{ts} queue,info simple queue <{user}> rate {mbps}M/{mbps}M dropped={num}",
   "{ts} interface {wan} traffic {mbps}Mbps sustained, queue drops rising",
   "{ts} queue tree parent total-limit reached, pcq drops {num}"],
  ["wan {wan} rx/tx {mbps}Mbps ({pct}% of capacity), queue drops={num}, latency {ms}ms",
   "simple queues={count}, top user {user} at {mbps}Mbps, avg ping {ms}ms"],
  ["Uplink saturated at peak hour, no per-user queue limits applied",
   "Queue limit for {user} set far above purchased package, starving others",
   "PCQ/queue-tree parent limit lower than actual uplink capacity",
   "Burst/queue misconfiguration causing bufferbloat and {ms} ms latency"],
  [["/queue simple print stats",
    "/queue simple add name={user} target={ip}/32 max-limit=20M/20M",
    "/interface monitor-traffic {wan} once"],
   ["/queue tree print stats",
    "/queue type set pcq-download pcq-rate=10M",
    "/queue simple set [find name=\"{user}\"] max-limit=25M/25M limit-at=10M/10M"],
   ["/tool torch {wan}",
    "/queue simple add name=lan-total target=10.0.0.0/8 max-limit=500M/500M",
    "/ping 8.8.8.8 count=20"]],
  ["/queue simple print stats where name=\"{user}\"",
   "/interface monitor-traffic {wan} once",
   "/ping 8.8.8.8 count=20"],
  ["Evening-only slowness with a flat-topped uplink graph means saturation; per-user queues share capacity fairly.",
   "Latency exploding under load is bufferbloat from unlimited queues on a full link."],
  ["সন্ধ্যায় স্লো আর আপলিংক গ্রাফ সমতল মানেই ব্যান্ডউইথ শেষ; প্রতি-ব্যবহারকারী কিউ দিলে ভাগ ঠিক হবে।",
   "লোডে পিং বেড়ে যাওয়া মানে সীমাহীন কিউ থেকে বাফারব্লোট।"],
  ["Sondhay slow ar uplink graph flat mane bandwidth saturated; per-user queue dile fair share hobe.",
   "Load e ping bere jawa mane unlimited queue theke bufferbloat hocche."]),

F("hotspot_login_failure", "mikrotik",
  ["Hotspot login page opens but users cannot log in at {area} cafe",
   "Voucher users get 'invalid username or password' on hotspot {iface}",
   "Hotspot clients stuck at login, redirect loop since {time}",
   "Paid hotspot user {user} login fails, trial users work fine"],
  ["হটস্পট লগইন পেজ আসে কিন্তু লগইন হচ্ছে না",
   "ভাউচার ব্যবহারকারীরা ভুল পাসওয়ার্ডের বার্তা পাচ্ছেন",
   "হটস্পট গ্রাহকরা লগইন পেজে আটকে আছেন"],
  ["hotspot login hocche na, page ashe kintu login fail",
   "voucher user ra invalid password bole {area} te",
   "hotspot e redirect loop, login page ghure ghure ashe",
   "{user} hotspot login korte parche na, trial user thik ache"],
  ["{ts} hotspot,info,debug {user} ({ip}): login failed: invalid username or password",
   "{ts} hotspot,error hotspot server on {iface} profile mismatch",
   "{ts} hotspot,info {mac} redirected to login, no auth attempt recorded"],
  ["hotspot active=0 hosts={count} login-failures={num} interface={iface}",
   "hotspot profile use-radius=yes, radius timeouts={num}"],
  ["Hotspot user {user} expired/disabled or wrong password in user manager",
   "Hotspot profile points to dead RADIUS server, auth never answered",
   "Walled-garden/DNS redirect broken so login POST never reaches router",
   "Hotspot server bound to wrong interface/profile on {iface}"],
  [["/ip hotspot user print where name=\"{user}\"",
    "/ip hotspot user set [find name=\"{user}\"] disabled=no limit-uptime=0s",
    "/ip hotspot active print"],
   ["/ip hotspot print",
    "/ip hotspot profile print",
    "/ip hotspot set [find interface={iface}] disabled=no"],
   ["/radius print",
    "/ip hotspot profile set [find name=hsprof1] use-radius=no",
    "/log print where topics~\"hotspot\""]],
  ["/ip hotspot active print where user=\"{user}\"",
   "/log print where topics~\"hotspot\"",
   "/ip hotspot host print"],
  ["The portal loads, so Wi-Fi and DHCP work; authentication itself is failing in the hotspot user/profile layer.",
   "Login POST failing while redirect works points to expired users or a dead RADIUS backend."],
  ["পোর্টাল আসছে মানে ওয়াইফাই ঠিক, সমস্যা হটস্পট অথেনটিকেশনে।",
   "রিডাইরেক্ট ঠিক কিন্তু লগইন ব্যর্থ মানে মেয়াদোত্তীর্ণ ব্যবহারকারী বা RADIUS বন্ধ।"],
  ["Portal ashe mane wifi thik, somossa hotspot authentication e.",
   "Redirect thik kintu login fail mane expired user ba RADIUS down."]),

F("radius_auth_failure", "mikrotik",
  ["All PPPoE/hotspot logins failing, RADIUS timeout errors in log",
   "Billing server {svc} down? No user can authenticate since {time}",
   "RADIUS requests timing out, {count} users locked out in {area}",
   "Auth fails for everyone but existing sessions keep working"],
  ["সব লগইন ব্যর্থ হচ্ছে, লগে RADIUS টাইমআউট দেখাচ্ছে",
   "বিলিং সার্ভার বন্ধ থাকায় কেউ অথেনটিকেট করতে পারছেন না",
   "RADIUS অনুরোধের উত্তর আসছে না, {count} জন আটকে আছেন"],
  ["radius timeout, sob login fail hocche {time} theke",
   "billing server down naki, kew authenticate korte parche na",
   "RADIUS response ashe na, {count} user atke ache",
   "notun login hoy na kintu purano session cholche"],
  ["{ts} radius,error RADIUS accounting request not sent: no response from {ip}",
   "{ts} pppoe,error authentication failed: RADIUS server not responding",
   "{ts} radius,info timeout after {num} retries server {ip}:{port}"],
  ["radius servers=1 timeouts={num} requests={count} responses=0",
   "auth success rate 0% last hour, active sessions {count} (old only)"],
  ["RADIUS server {ip} unreachable/down, auth requests time out",
   "RADIUS shared secret mismatch between router and server {ip}",
   "UDP 1812/1813 blocked by firewall toward RADIUS server",
   "RADIUS service stopped on billing server after update"],
  [["/radius print",
    "/ping {ip} count=5",
    "/radius set [find address={ip}] secret=\"<shared-secret>\" timeout=3s"],
   ["/radius monitor [find address={ip}] once",
    "/ip firewall filter print where dst-port=1812",
    "/log print where topics~\"radius\""],
   ["/tool traceroute {ip}",
    "/radius add service=ppp,hotspot address={ip} secret=\"<shared-secret>\" authentication-port=1812 accounting-port=1813",
    "/ppp aaa set use-radius=yes"]],
  ["/radius monitor [find address={ip}] once",
   "/log print where topics~\"radius\"",
   "/ppp active print count-only"],
  ["Existing sessions survive but every new login times out, the signature of a dead or unreachable RADIUS server.",
   "Zero RADIUS responses with requests flowing means server, secret, or UDP path is broken."],
  ["পুরনো সেশন চললেও নতুন লগইন টাইমআউট মানে RADIUS সার্ভার বন্ধ।",
   "অনুরোধ যাচ্ছে কিন্তু উত্তর নেই মানে সার্ভার, সিক্রেট বা UDP পথে সমস্যা।"],
  ["Purano session cholleo notun login timeout mane RADIUS server down.",
   "Request jacche response nai mane server, secret ba UDP path e somossa."]),

F("interface_flapping", "mikrotik",
  ["Interface {iface} going up/down every few minutes, users dropping",
   "Link flapping on {iface} at {host}, PPPoE sessions resetting",
   "Port {iface} link-down link-up repeatedly since {time}",
   "Fiber port {iface} flaps when traffic crosses {mbps} Mbps"],
  ["{iface} ইন্টারফেস বারবার আপ-ডাউন হচ্ছে, গ্রাহকরা বিচ্ছিন্ন হচ্ছেন",
   "{host} এ লিংক ফ্ল্যাপিং হচ্ছে, সেশন রিসেট হচ্ছে",
   "{time} থেকে পোর্ট বারবার ডাউন-আপ হচ্ছে"],
  ["{iface} up down hocche bar bar, user disconnect hoye jay",
   "link flapping {host} e, session reset hocche",
   "port down up kore {time} theke, net ashe jay",
   "traffic barlei {iface} flap kore"],
  ["{ts} interface,info {iface} link down",
   "{ts} interface,info {iface} link up (speed 1G full duplex)",
   "{ts} interface,warning {iface} link down/up x{num} in last hour"],
  ["{iface} link-downs={num} last-hour, rx-errors={num}, speed renegotiating 100M/1G",
   "interface {iface} running toggles, last-change {num}s ago, flaps today={count}"],
  ["Bad/loose cable or SFP on {iface} causing link renegotiation",
   "Duplex/speed auto-negotiation mismatch with far-end device",
   "Damaged fiber patch cord or dirty connector on {iface}",
   "Failing switch port / media converter upstream of {iface}"],
  [["/interface print where name={iface}",
    "/interface ethernet print stats where name={iface}",
    "/interface ethernet set [find name={iface}] auto-negotiation=no speed=1Gbps full-duplex=yes"],
   ["/log print where topics~\"interface\"",
    "/interface ethernet monitor {iface} once",
    "/interface set [find name={iface}] comment=\"check-cable-sfp\""],
   ["/interface ethernet print detail where name={iface}",
    "/interface set [find name={iface}] mtu=1500",
    "/ping {gw} count=50"]],
  ["/log print where message~\"{iface}\"",
   "/interface ethernet monitor {iface} once",
   "/ping {gw} count=50"],
  ["Repeated link down/up with error counters points to physical layer: cable, SFP, or negotiation mismatch.",
   "Sessions reset exactly when the link flaps, so fix the physical link first."],
  ["বারবার লিংক ডাউন-আপ মানে ক্যাবল, SFP বা নেগোসিয়েশনের সমস্যা।",
   "লিংক ফ্ল্যাপের সাথে সেশন রিসেট হয়, আগে ফিজিক্যাল লিংক ঠিক করতে হবে।"],
  ["Bar bar link down-up mane cable, SFP ba negotiation er somossa.",
   "Link flap er shathe session reset hoy, age physical link thik korte hobe."]),

F("router_cpu_overload", "mikrotik",
  ["Router CPU at {pct}% constantly, WinBox very slow at {host}",
   "CPU 100% on {model}, users complain lag and drops",
   "Router unresponsive during peak, CPU pinned, ping {ms} ms to gateway",
   "CPU spiked after enabling queues/firewall rules on {host}"],
  ["রাউটারের CPU {pct}% এ আটকে আছে, WinBox খুব স্লো",
   "{model} এ CPU ১০০%, গ্রাহকদের ল্যাগ হচ্ছে",
   "পিক সময়ে রাউটার সাড়া দিচ্ছে না, CPU পূর্ণ"],
  ["router CPU {pct}% hoye ache, winbox slow {host} e",
   "CPU 100% {model} e, user lag pacche",
   "peak time e router hang kore, gateway ping {ms}ms",
   "queue/firewall on korar por CPU bere geche"],
  ["{ts} system,warning cpu load {pct}% on {host}",
   "{ts} system,error profiler: firewall {pct}% queueing {num}%",
   "{ts} system,info winbox connection from {ip} slow response"],
  ["cpu-load={pct}% cpu-count=4 free-memory low, sessions={count}, queues={num}",
   "tool profile: firewall {pct}% networking {num}% dns {num}%"],
  ["Too many firewall/queue rules for {model} CPU at {count} sessions",
   "DNS cache / open resolver abuse saturating CPU",
   "Connection tracking table huge from P2P/NAT load",
   "FastTrack disabled so all traffic hits slow-path CPU"],
  [["/system resource print",
    "/tool profile cpu=all",
    "/ip firewall filter print stats"],
   ["/ip firewall connection tracking print",
    "/ip firewall filter add chain=forward action=fasttrack-connection connection-state=established,related place-before=0",
    "/system resource monitor once"],
   ["/queue simple print count-only",
    "/ip dns set allow-remote-requests=no",
    "/tool profile"]],
  ["/system resource print",
   "/tool profile cpu=all",
   "/ping {gw} count=20"],
  ["CPU pinned with firewall/queueing on top means the router is undersized or missing FastTrack for this load.",
   "Slow WinBox plus gateway latency confirms control plane starved by data-plane CPU."],
  ["CPU পূর্ণ আর ফায়ারওয়াল শীর্ষে মানে রাউটার ছোট বা FastTrack বন্ধ।",
   "WinBox স্লো আর গেটওয়ে লেটেন্সি মানে CPU চাপে আছে।"],
  ["CPU full ar firewall top e mane router choto ba FastTrack off ache.",
   "WinBox slow ar gateway latency mane CPU pressure e ache."]),

F("router_memory_exhaustion", "mikrotik",
  ["Router free memory near zero, services restarting on {host}",
   "{model} memory {pct}% used, PPPoE logins failing intermittently",
   "Router reboots every few days, memory leak suspected",
   "Free RAM dropped from 400MB to almost nothing in {days} days"],
  ["রাউটারের ফ্রি মেমোরি প্রায় শেষ, সার্ভিস রিস্টার্ট হচ্ছে",
   "{model} এ মেমোরি {pct}% ব্যবহৃত, লগইন মাঝে মাঝে ব্যর্থ",
   "কয়েকদিন পরপর রাউটার রিবুট হচ্ছে"],
  ["router memory sesh, free RAM nai bollei chole {host} e",
   "memory {pct}% used, PPPoE login majhe majhe fail kore",
   "router koyekdin por por reboot hoy, memory leak mone hoy",
   "free RAM kome geche {days} dine"],
  ["{ts} system,error memory low: free {num}KiB, killing dns cache",
   "{ts} system,warning router rebooted, reason: watchdog / out of memory",
   "{ts} system,info free-memory={num}KiB total-memory=1GiB uptime={days}d"],
  ["free-memory={num}KiB ({pct}% used) uptime={days}d sessions={count} conntrack={num}",
   "dns cache entries={num}, dhcp leases={count}, free RAM falling daily"],
  ["Memory leak / oversized DNS cache exhausting RAM on {model}",
   "Connection tracking table grown huge ({num} entries)",
   "Too many queues/logs stored in RAM (memory log buffer huge)",
   "Firmware bug leaking memory over {days} days uptime"],
  [["/system resource print",
    "/ip dns cache print count-only",
    "/ip dns cache flush"],
   ["/ip firewall connection tracking print",
    "/ip firewall connection tracking set tcp-established-timeout=1h",
    "/system logging action print"],
   ["/system resource monitor once",
    "/system logging action set memory memory-lines=100",
    "/system package update check-for-updates"]],
  ["/system resource print",
   "/system resource monitor once",
   "/log print where topics~\"system\""],
  ["Steadily falling free RAM over days with service restarts indicates cache/conntrack growth or a leak.",
   "Flushing caches and shrinking tables buys time; firmware update addresses known leaks."],
  ["দিনে দিনে ফ্রি RAM কমা মানে ক্যাশ বা কানেকশন টেবিল বেড়ে যাওয়া।",
   "ক্যাশ খালি করলে সাময়িক স্বস্তি, ফার্মওয়্যার আপডেটে লিক ঠিক হয়।"],
  ["Dine dine free RAM koma mane cache ba connection table bere jawa.",
   "Cache flush e samoyik relief, firmware update e leak thik hoy."]),

F("dns_failure", "mikrotik",
  ["Internet connected but websites do not open, WhatsApp calls work",
   "Ping 8.8.8.8 works, ping google.com fails for all clients",
   "DNS resolution failing in {area}, apps with cached IPs still work",
   "Browser says DNS_PROBE_FINISHED_NXDOMAIN for every site"],
  ["ইন্টারনেট আছে কিন্তু ওয়েবসাইট খোলে না, হোয়াটসঅ্যাপ কল চলে",
   "8.8.8.8 পিং হয় কিন্তু google.com পিং হয় না",
   "{area} তে DNS কাজ করছে না, সাইট খুলছে না"],
  ["net ache kintu website khole na, whatsapp call chole",
   "8.8.8.8 ping hoy google.com ping hoy na",
   "DNS problem mone hocche, sob site NXDOMAIN bole",
   "app chole browser e site khole na {area} te"],
  ["{ts} dns,error query from {ip}: no servers could be reached",
   "{ts} dns,warning cache full, upstream {gw} not responding",
   "{ts} dhcp,info dns-server option empty for network {ip}/24"],
  ["dns servers={gw} queries={num} failures={count} cache-size={num}",
   "ping 8.8.8.8 ok {ms}ms, nslookup via router timeout"],
  ["Router DNS upstream server dead / wrong DNS configured",
   "DHCP handing clients a dead DNS server address",
   "allow-remote-requests off so clients cannot use router DNS",
   "UDP 53 blocked/filtered toward upstream resolvers"],
  [["/ip dns print",
    "/ip dns set servers=8.8.8.8,1.1.1.1 allow-remote-requests=yes",
    "/ip dns cache flush"],
   ["/ip dhcp-server network print",
    "/ip dhcp-server network set [find] dns-server=8.8.8.8,1.1.1.1",
    "/ping google.com count=5"],
   ["/ip firewall filter print where dst-port=53",
    "/tool dns-update print",
    "/resolve google.com server=8.8.8.8"]],
  ["/ping google.com count=5",
   "/resolve google.com",
   "/ip dns print"],
  ["IP connectivity works but names fail, so it is DNS, not the uplink; pointing to working resolvers fixes it.",
   "Cached-IP apps working while browsing fails is the classic DNS outage signature."],
  ["আইপি চললেও নাম কাজ না করা মানেই DNS সমস্যা, আপলিংক ঠিক আছে।",
   "ক্যাশ করা অ্যাপ চলা আর ব্রাউজিং বন্ধ হওয়া DNS বিভ্রাটের লক্ষণ।"],
  ["IP cholleo name kaj na kora mane DNS problem, uplink thik ache.",
   "Cached app chole browsing bondho mane DNS outage er lokkhon."]),

F("uplink_down", "mikrotik",
  ["Total internet down in {area}, gateway ping works, upstream dead",
   "Uplink {wan} no traffic, default route inactive since {time}",
   "All {count} users offline, router itself cannot ping 8.8.8.8",
   "ISP upstream fiber cut suspected, {host} isolated"],
  ["{area} তে সম্পূর্ণ ইন্টারনেট বন্ধ, আপস্ট্রিম সাড়া দিচ্ছে না",
   "আপলিংক {wan} এ কোনো ট্রাফিক নেই, ডিফল্ট রুট নিষ্ক্রিয়",
   "সব {count} গ্রাহক অফলাইন, রাউটার থেকেও পিং হচ্ছে না"],
  ["puro net down {area} te, upstream dead mone hocche",
   "uplink {wan} e traffic nai, default route inactive",
   "sob {count} user offline, router thekeo 8.8.8.8 ping hoy na",
   "fiber cut hote pare, {host} isolated hoye geche"],
  ["{ts} interface,info {wan} link down",
   "{ts} route,warning default route via {gw} unreachable, check-gateway failed",
   "{ts} system,error netwatch host 8.8.8.8 down"],
  ["wan {wan} rx=0 tx={num}bps, default route inactive, users={count} idle",
   "ping {gw} timeout, ping 8.8.8.8 timeout, lan ok"],
  ["Upstream fiber/link cut on {wan} toward provider",
   "Default gateway {gw} unreachable, provider-side outage",
   "PPPoE/DHCP WAN client on {wan} lost its address/session",
   "Wrong default route / distance after config change"],
  [["/interface print where name={wan}",
    "/ip route print where dst-address=0.0.0.0/0",
    "/ping {gw} count=10"],
   ["/ip dhcp-client print",
    "/interface pppoe-client print",
    "/tool traceroute 8.8.8.8"],
   ["/interface ethernet monitor {wan} once",
    "/ip address print where interface={wan}",
    "/log print where topics~\"interface\""]],
  ["/ping {gw} count=10",
   "/ping 8.8.8.8 count=10",
   "/ip route print where dst-address=0.0.0.0/0"],
  ["LAN and gateway-side checks pass but nothing leaves the WAN, so the fault is upstream of the router.",
   "Inactive default route plus zero WAN RX confirms link/provider failure, not client config."],
  ["LAN ঠিক কিন্তু WAN দিয়ে কিছু যাচ্ছে না, সমস্যা আপস্ট্রিমে।",
   "ডিফল্ট রুট নিষ্ক্রিয় আর WAN RX শূন্য মানেই লিংক/প্রোভাইডার সমস্যা।"],
  ["LAN thik kintu WAN diye kichu jacche na, somossa upstream e.",
   "Default route inactive ar WAN RX zero mane link/provider problem."]),

F("ip_conflict", "mikrotik",
  ["Two devices fighting over {ip}, connection drops randomly",
   "Windows says IP address conflict on network in {area}",
   "User {user} gets kicked when another device powers on",
   "ARP table shows {ip} flipping between two MAC addresses"],
  ["দুটি ডিভাইস একই আইপি {ip} নিয়ে লড়ছে, সংযোগ ছিন্ন হচ্ছে",
   "উইন্ডোজ আইপি কনফ্লিক্টের বার্তা দিচ্ছে",
   "অন্য ডিভাইস চালু হলেই {user} বিচ্ছিন্ন হয়ে যান"],
  ["IP conflict hocche {ip} niye, net ashe jay",
   "windows bole IP address conflict {area} te",
   "onno device on holei {user} disconnect hoye jay",
   "ARP te {ip} dui MAC er moddhe flip kore"],
  ["{ts} dhcp,error conflict detected for {ip} mac {mac}",
   "{ts} arp,warning {ip} claimed by {mac} and another host",
   "{ts} dhcp,info lease {ip} declined by client {user}"],
  ["arp entries flip for {ip}: {mac} vs other, drops={num}/hour",
   "dhcp lease {ip} bound to {user} but static host also using it"],
  ["Static IP {ip} set manually inside DHCP pool range",
   "Duplicate static assignment of {ip} to two customers",
   "DHCP lease not reserved, pool reissued {ip} to another client",
   "Rogue router/DHCP server handing out overlapping addresses"],
  [["/ip arp print where address={ip}",
    "/ip dhcp-server lease print where address={ip}",
    "/ip dhcp-server lease make-static [find address={ip}]"],
   ["/ip dhcp-server lease print detail where mac-address={mac}",
    "/ip pool print",
    "/ping {ip} count=20"],
   ["/tool ip-scan interface={iface} duration=10s",
    "/ip dhcp-server set [find interface={iface}] conflict-detection=yes",
    "/ip arp print"]],
  ["/ip arp print where address={ip}",
   "/ping {ip} count=20",
   "/ip dhcp-server lease print where address={ip}"],
  ["The same address answered by two MACs causes random drops; reserving the lease and moving statics out of the pool ends it.",
   "Drops timed with another device powering on is textbook IP conflict."],
  ["একই আইপি দুটি MAC উত্তর দিলে সংযোগ ছিন্ন হয়; লিজ রিজার্ভ করলে ঠিক হবে।",
   "অন্য ডিভাইস চালু হলেই বিচ্ছিন্ন হওয়া আইপি কনফ্লিক্টের লক্ষণ।"],
  ["Ek IP dui MAC answer dile drop hoy; lease reserve korle thik hobe.",
   "Onno device on holei disconnect mane IP conflict er lokkhon."]),

F("arp_issue", "mikrotik",
  ["Client {user} has IP {ip} but gateway ARP incomplete, no traffic",
   "Ping to {ip} fails though link up, ARP entry missing/stale",
   "After router swap, users cannot reach gateway until reboot",
   "Intermittent reachability to {ip}, ARP timeouts in log"],
  ["{user} এর আইপি আছে কিন্তু গেটওয়ে ARP অসম্পূর্ণ, ট্রাফিক নেই",
   "{ip} তে পিং হচ্ছে না যদিও লিংক আপ, ARP এন্ট্রি নেই",
   "রাউটার বদলের পর গ্রাহকরা গেটওয়ে পাচ্ছেন না"],
  ["IP ache {ip} kintu gateway ARP incomplete, traffic nai",
   "ping hoy na {ip} te link up thakleo, ARP entry nai",
   "router change er por user gateway pay na reboot chara",
   "majhe majhe {ip} reach hoy na, ARP timeout"],
  ["{ts} arp,warning incomplete ARP entry for {ip} on {iface}",
   "{ts} interface,info {iface} arp reply from {mac} not learned",
   "{ts} dhcp,info lease {ip} bound but arp-add failed"],
  ["arp table entries={num}, incomplete={count}, iface {iface} arp=reply-only",
   "ping {gw} ok, ping {ip} 100% loss, mac {mac} in bridge host table"],
  ["Interface {iface} set arp=reply-only without static ARP entries",
   "Stale ARP entry pointing {ip} to old MAC after device swap",
   "ARP timeout too short / proxy-arp misconfiguration on {iface}",
   "Bridge horizon/filter blocking ARP broadcasts"],
  [["/ip arp print where address={ip}",
    "/interface set [find name={iface}] arp=enabled",
    "/ping {ip} count=10"],
   ["/ip arp remove [find address={ip}]",
    "/ip dhcp-server lease set [find address={ip}] add-arp=yes",
    "/ip arp print"],
   ["/interface bridge host print where mac-address={mac}",
    "/ip settings set arp-timeout=30s",
    "/tool sniffer quick interface={iface} ip-protocol=arp"]],
  ["/ip arp print where address={ip}",
   "/ping {ip} count=10",
   "/interface print where name={iface}"],
  ["Link and IP are fine but no MAC resolution means ARP mode or stale entries block traffic.",
   "Reply-only ARP without static entries silently drops new clients."],
  ["লিংক ও আইপি ঠিক কিন্তু MAC মিলছে না মানে ARP মোড বা পুরনো এন্ট্রির সমস্যা।",
   "স্ট্যাটিক এন্ট্রি ছাড়া reply-only ARP নতুন গ্রাহক আটকে দেয়।"],
  ["Link IP thik kintu MAC milche na mane ARP mode ba stale entry problem.",
   "Static entry chara reply-only ARP notun client atke dey."]),

F("firewall_misconfig", "mikrotik",
  ["After adding firewall rule, all clients lost internet in {area}",
   "Port forwarding to {ip}:{port} not working from outside",
   "Some sites/apps blocked since {time}, rule order suspected",
   "VPN/remote access to {host} broke after security hardening"],
  ["ফায়ারওয়াল রুল যোগের পর সব গ্রাহকের ইন্টারনেট বন্ধ",
   "{ip}:{port} এ পোর্ট ফরওয়ার্ডিং বাইরে থেকে কাজ করছে না",
   "{time} থেকে কিছু সাইট/অ্যাপ ব্লক হচ্ছে"],
  ["firewall rule dewar por sobar net bondho {area} te",
   "port forward {ip}:{port} baire theke kaj kore na",
   "kichu site/app block hocche {time} theke, rule order somossa",
   "security harden korar por remote access bondho"],
  ["{ts} firewall,info forward drop in:{iface} out:{wan} src {ip} dst-port {port}",
   "{ts} system,info filter rule added by {user} chain=forward action=drop",
   "{ts} firewall,warning input drop from {pubip} to {port}"],
  ["filter rules={num}, drop counter rising {count}/min, nat dstnat hits=0",
   "forward chain first rule drop all, established/related accept missing"],
  ["Drop-all forward rule placed before accept established/related",
   "Dstnat rule missing/wrong in-interface for port {port}",
   "Input chain blocking management/VPN ports on {host}",
   "Address-list typo causing legitimate clients to match drop rule"],
  [["/ip firewall filter print stats",
    "/ip firewall filter add chain=forward action=accept connection-state=established,related place-before=0",
    "/ip firewall filter print"],
   ["/ip firewall nat print where dst-port={port}",
    "/ip firewall nat add chain=dstnat dst-port={port} protocol=tcp in-interface={wan} action=dst-nat to-addresses={ip} to-ports={port}",
    "/ip firewall filter add chain=forward dst-address={ip} dst-port={port} protocol=tcp action=accept"],
   ["/ip firewall address-list print",
    "/ip firewall filter disable [find comment~\"block\"]",
    "/log print where topics~\"firewall\""]],
  ["/ip firewall filter print stats",
   "/ping 8.8.8.8 count=5",
   "/ip firewall nat print stats where dst-port={port}"],
  ["Breakage starting exactly with a rule change and rising drop counters prove rule order/scope is wrong.",
   "Established traffic must be accepted before any drop-all, or return traffic dies."],
  ["রুল বদলের সাথে সাথে ভাঙন আর ড্রপ কাউন্টার বাড়া মানে রুলের ক্রম ভুল।",
   "ড্রপ-অলের আগে established ট্রাফিক গ্রহণ না করলে উত্তর ফিরবে না।"],
  ["Rule change er shathe vanga ar drop counter bara mane rule order vul.",
   "Drop-all er age established accept na korle reply firbe na."]),

F("ntp_clock_drift", "mikrotik",
  ["Router clock wrong by hours, logs and hotspot vouchers messed up",
   "Time on {host} drifts, certificates failing, schedule not running",
   "Router shows year 1970 after reboot, NTP not syncing",
   "Billing mismatch because NAS clock off by {num} minutes"],
  ["রাউটারের ঘড়ি ঘণ্টার পর ঘণ্টা ভুল, লগ ও ভাউচার এলোমেলো",
   "{host} এর সময় সরে যাচ্ছে, সার্টিফিকেট ব্যর্থ হচ্ছে",
   "রিবুটের পর রাউটারে ১৯৭০ সাল দেখাচ্ছে, NTP সিঙ্ক হচ্ছে না"],
  ["router clock vul, koyek ghonta pichiye ache {host} e",
   "time drift hocche, certificate fail kore, schedule chole na",
   "reboot er por 1970 sal dekhay, NTP sync hoy na",
   "NAS clock {num} minute off, billing mismatch hocche"],
  ["{ts} ntp,error NTP server {ip} not reachable",
   "{ts} system,warning clock drift {num}s, ntp client unsynchronized",
   "{ts} certificate,error validity check failed: time {ts}"],
  ["system clock offset {num}min, ntp synchronized=no, uptime {days}d",
   "ntp client enabled=no servers=empty timezone wrong"],
  ["NTP client disabled / no servers configured on {host}",
   "UDP 123 blocked so NTP sync never completes",
   "Wrong time zone set, clock offset by hours",
   "No RTC battery, clock resets on every reboot"],
  [["/system clock print",
    "/system ntp client set enabled=yes servers=pool.ntp.org,time.google.com",
    "/system clock set time-zone-name=Asia/Dhaka"],
   ["/system ntp client print",
    "/ip firewall filter print where dst-port=123",
    "/ping pool.ntp.org count=5"],
   ["/system clock print detail",
    "/system ntp client set enabled=yes mode=unicast servers=162.159.200.123",
    "/log print where topics~\"ntp\""]],
  ["/system clock print",
   "/system ntp client print",
   "/log print where topics~\"ntp\""],
  ["Wrong time breaks certificates, vouchers and accounting; NTP sync plus Asia/Dhaka timezone fixes it.",
   "Clock resetting to 1970 after reboot means no NTP sync is configured."],
  ["ভুল সময়ে সার্টিফিকেট, ভাউচার ও হিসাব ভাঙে; NTP ও Asia/Dhaka টাইমজোন ঠিক করলেই হবে।",
   "রিবুটে ১৯৭০ দেখানো মানে NTP সিঙ্ক নেই।"],
  ["Vul time e certificate, voucher, hisab vange; NTP ar Asia/Dhaka timezone thik korlei hobe.",
   "Reboot e 1970 dekhano mane NTP sync configure kora nai."]),

F("firmware_bug", "mikrotik",
  ["Router crashes/reboots randomly since firmware upgrade on {host}",
   "Known bug symptoms: {iface} stops passing traffic until reboot",
   "After RouterOS update, PPPoE sessions drop every {num} minutes",
   "{model} watchdog reboots daily since upgrade {days} days ago"],
  ["ফার্মওয়্যার আপগ্রেডের পর থেকে রাউটার এলোমেলো রিবুট হচ্ছে",
   "{iface} ট্রাফিক বন্ধ করে দেয় রিবুট না দেওয়া পর্যন্ত",
   "আপডেটের পর প্রতি {num} মিনিটে সেশন ছিন্ন হচ্ছে"],
  ["firmware update er por router random reboot hocche {host} e",
   "{iface} traffic bondho kore dey reboot na dile",
   "update er por {num} minute por por session drop kore",
   "watchdog reboot daily, upgrade er {days} din por theke"],
  ["{ts} system,error router was rebooted without proper shutdown, possibly kernel failure",
   "{ts} system,warning watchdog timer expired on {host}",
   "{ts} system,info RouterOS upgraded, supout.rif generated after crash"],
  ["uptime resets daily, version current, cpu spikes {pct}% before crash, sessions={count}",
   "crash count={num} since upgrade, free memory normal, logs show kernel failure"],
  ["RouterOS firmware bug/regression after recent upgrade",
   "Corrupted configuration carried across upgrade on {host}",
   "Hardware fault exposed by new firmware (RAM/flash)",
   "Incompatible package (extra packages) crashing system"],
  [["/system resource print",
    "/system package print",
    "/system package update check-for-updates"],
   ["/log print where topics~\"system\"",
    "/system sup-output name=crash-report",
    "/system package update install"],
   ["/system health print",
    "/system routerboard print",
    "/export file=backup-before-fix"]],
  ["/system resource print",
   "/log print where topics~\"system\"",
   "/system package print"],
  ["Crashes starting right after an upgrade with kernel-failure logs indicate a firmware regression; update or roll back with a backup first.",
   "Watchdog reboots plus supout generation are the classic firmware-bug signature."],
  ["আপগ্রেডের পর কার্নেল ব্যর্থতার লগ মানে ফার্মওয়্যার রিগ্রেশন; ব্যাকআপ নিয়ে আপডেট/রোলব্যাক করতে হবে।",
   "ওয়াচডগ রিবুট ফার্মওয়্যার বাগের লক্ষণ।"],
  ["Upgrade er por kernel failure log mane firmware regression; backup niye update/rollback korte hobe.",
   "Watchdog reboot firmware bug er lokkhon."]),

F("nginx_down", "linux",
  ["Website down, nginx not responding on {host}, port {port} closed",
   "502/connection refused from {svc}, nginx service failed",
   "Nginx crashed after config edit, site unreachable since {time}",
   "Customers cannot open billing portal, nginx inactive (dead)"],
  ["ওয়েবসাইট বন্ধ, {host} এ nginx সাড়া দিচ্ছে না",
   "{svc} থেকে সংযোগ প্রত্যাখ্যান হচ্ছে, nginx ব্যর্থ",
   "কনফিগ সম্পাদনার পর nginx ক্র্যাশ করেছে"],
  ["website down, nginx response kore na {host} e",
   "billing portal khole na, nginx inactive dead dekhay",
   "config edit er por nginx crash, site unreachable {time} theke",
   "502 ashe, nginx service failed"],
  ["{ts} nginx[1234]: emerg bind() to 0.0.0.0:{port} failed (98: Address already in use)",
   "{ts} systemd[1]: nginx.service: Failed with result 'exit-code'",
   "{ts} nginx: [emerg] unknown directive in /etc/nginx/nginx.conf:42"],
  ["systemctl is-active nginx = failed, ss -tlnp shows no :{port} listener, load {num}",
   "nginx master process absent, error log tail shows emerg, uptime {days}d"],
  ["Nginx config syntax error preventing startup",
   "Nginx service stopped/crashed and not restarted",
   "Port {port} already bound by another process",
   "TLS certificate file missing/expired breaking nginx start"],
  [["sudo nginx -t",
    "sudo systemctl restart nginx",
    "sudo systemctl status nginx --no-pager"],
   ["sudo journalctl -u nginx -n 50 --no-pager",
    "sudo nginx -t && sudo systemctl reload nginx",
    "curl -I http://127.0.0.1:{port}"],
   ["ss -tlnp | grep :{port}",
    "sudo tail -n 50 /var/log/nginx/error.log",
    "sudo systemctl enable --now nginx"]],
  ["curl -I http://127.0.0.1:{port}",
   "sudo systemctl is-active nginx",
   "ss -tlnp | grep :{port}"],
  ["Service failed state plus emerg in the error log means nginx never started; config test pinpoints the line.",
   "Connection refused with no listener confirms the daemon is down, not the network."],
  ["সার্ভিস ব্যর্থ আর এরর লগে emerg মানে nginx চালুই হয়নি; কনফিগ টেস্টে লাইন ধরা পড়বে।",
   "লিসেনার না থাকা মানে ডেমন বন্ধ, নেটওয়ার্ক ঠিক আছে।"],
  ["Service failed ar error log e emerg mane nginx start ei hoyni; config test e line dhora porbe.",
   "Listener na thaka mane daemon down, network thik ache."]),

F("apache_down", "linux",
  ["Apache down on {host}, websites show connection refused",
   "httpd failed to start after update, {svc} offline since {time}",
   "Apache2 inactive, port {port} not listening, clients angry",
   "PHP sites down, apache error log shows AH00526 config error"],
  ["{host} এ Apache বন্ধ, ওয়েবসাইটে সংযোগ প্রত্যাখ্যান হচ্ছে",
   "আপডেটের পর httpd চালু হচ্ছে না, {svc} অফলাইন",
   "Apache2 নিষ্ক্রিয়, পোর্ট {port} শুনছে না"],
  ["apache down {host} e, website connection refused",
   "update er por httpd start hoy na, {svc} offline",
   "apache2 inactive, port {port} listen kore na",
   "php site down, apache config error dekhay"],
  ["{ts} apache2[2345]: AH00526: Syntax error on line 12 of /etc/apache2/sites-enabled/000-default.conf",
   "{ts} systemd[1]: apache2.service: Failed with result 'exit-code'",
   "{ts} httpd: (98)Address already in use: AH00072: make_sock could not bind to {port}"],
  ["systemctl is-active apache2 = failed, no :{port} listener, load {num}",
   "apachectl configtest fails, error log AH00526, uptime {days}d"],
  ["Apache virtual-host config syntax error (AH00526)",
   "Apache service stopped after package update",
   "Port {port} conflict with nginx/other daemon",
   "Missing module/certificate file breaking Apache startup"],
  [["sudo apachectl configtest",
    "sudo systemctl restart apache2",
    "sudo systemctl status apache2 --no-pager"],
   ["sudo journalctl -u apache2 -n 50 --no-pager",
    "sudo a2ensite 000-default.conf && sudo systemctl reload apache2",
    "curl -I http://127.0.0.1:{port}"],
   ["ss -tlnp | grep :{port}",
    "sudo tail -n 50 /var/log/apache2/error.log",
    "sudo systemctl enable --now apache2"]],
  ["curl -I http://127.0.0.1:{port}",
   "sudo systemctl is-active apache2",
   "sudo apachectl configtest"],
  ["AH00526 means a config syntax error stopped Apache; configtest names the exact file and line.",
   "No listener on the web port confirms the daemon is down."],
  ["AH00526 মানে কনফিগ সিনট্যাক্স ভুলে Apache বন্ধ; configtest সঠিক লাইন দেখাবে।",
   "ওয়েব পোর্টে লিসেনার না থাকা মানে ডেমন বন্ধ।"],
  ["AH00526 mane config syntax vule Apache bondho; configtest exact line dekhabe.",
   "Web port e listener na thaka mane daemon down."]),

F("disk_full", "linux",
  ["Server disk 100% full, services failing on {host}",
   "No space left on device errors, billing app cannot write logs",
   "Disk filled in {days} days, database writes failing",
   "/var partition full, mail and web both broken since {time}"],
  ["সার্ভারের ডিস্ক ১০০% পূর্ণ, সার্ভিস ব্যর্থ হচ্ছে",
   "ডিভাইসে জায়গা নেই এরর, অ্যাপ লগ লিখতে পারছে না",
   "{days} দিনে ডিস্ক ভরে গেছে, ডাটাবেস লেখা ব্যর্থ"],
  ["disk full 100%, service fail hocche {host} e",
   "no space left bole, billing app log likhte pare na",
   "{days} dine disk vore geche, database write fail",
   "/var full, mail web dutoi bondho {time} theke"],
  ["{ts} kernel: EXT4-fs warning: no space left on device /dev/sda1",
   "{ts} app[999]: OSError: [Errno 28] No space left on device",
   "{ts} systemd-journald: /var/log/journal usage {pct}% of filesystem"],
  ["df -h: / {pct}% used 0 avail, inodes {num}%, largest /var/log {num}G",
   "du shows logs/backups {num}G, disk {pct}% full, load {num}"],
  ["Log files/journal grew unbounded and filled the disk",
   "Old backups/dumps in /var/backups consuming all space",
   "Database binary logs or core dumps filling partition",
   "Docker images/volumes exhausting root filesystem"],
  [["df -h",
    "sudo du -sh /var/log/* | sort -h | tail -20",
    "sudo journalctl --vacuum-time=7d"],
   ["df -i",
    "sudo find /var/log -name '*.gz' -mtime +30 -print",
    "sudo logrotate -f /etc/logrotate.conf"],
   ["sudo du -xh / --max-depth=1 2>/dev/null | sort -h",
    "ls -lh /var/backups/",
    "df -h /var"]],
  ["df -h",
   "sudo journalctl --disk-usage",
   "ls -lh /var/log/ | tail"],
  ["Errno 28 with df at 100% means writes fail everywhere; trimming journals/logs and rotating restores space.",
   "Find the biggest consumer first instead of deleting blindly."],
  ["Errno 28 আর df ১০০% মানে সব লেখা ব্যর্থ; জার্নাল/লগ ছাঁটাই করলেই জায়গা ফিরবে।",
   "অন্ধভাবে না মুছে আগে সবচেয়ে বড় ভোক্তা খুঁজতে হবে।"],
  ["Errno 28 ar df 100% mane sob write fail; journal/log trim korlei jayga firbe.",
   "Na bujhe delete na kore age boro consumer khujte hobe."]),

F("mysql_down", "linux",
  ["MySQL down, billing software cannot connect to database",
   "MariaDB failed to start on {host}, error 2002 socket missing",
   "Database connection refused since {time}, portal showing DB error",
   "MySQL crashes on startup, InnoDB recovery messages in log"],
  ["MySQL বন্ধ, বিলিং সফটওয়্যার ডাটাবেসে সংযোগ করতে পারছে না",
   "{host} এ MariaDB চালু হচ্ছে না, সকেট নেই",
   "{time} থেকে ডাটাবেস সংযোগ প্রত্যাখ্যান হচ্ছে"],
  ["mysql down, billing software database connect korte parche na",
   "mariadb start hoy na {host} e, socket missing error 2002",
   "database connection refused {time} theke, portal e DB error",
   "mysql startup e crash kore, InnoDB recovery log ashe"],
  ["{ts} mysqld[3456]: InnoDB: Unable to lock ./ibdata1 error: 11",
   "{ts} systemd[1]: mysql.service: Failed with result 'exit-code'",
   "{ts} mysqld: [ERROR] Can't start server: Bind on TCP/IP port: Address already in use"],
  ["systemctl is-active mysql = failed, no :3306 listener, disk {pct}%, RAM free {num}MB",
   "mysql error log tail: InnoDB crash recovery, uptime {days}d before crash"],
  ["MySQL crashed / OOM-killed and service not restarted",
   "Disk full preventing InnoDB writes and startup",
   "Corrupted InnoDB tablespace or lock file left behind",
   "Config error (bind-address/port) after edit"],
  [["sudo systemctl status mysql --no-pager",
    "sudo journalctl -u mysql -n 50 --no-pager",
    "sudo systemctl restart mysql"],
   ["df -h",
    "sudo tail -n 50 /var/log/mysql/error.log",
    "mysqladmin -u root -p ping"],
   ["free -h",
    "ss -tlnp | grep :3306",
    "sudo systemctl enable --now mysql"]],
  ["mysqladmin -u root -p ping",
   "sudo systemctl is-active mysql",
   "ss -tlnp | grep :3306"],
  ["Connection refused with no 3306 listener means mysqld is down; journal/error log shows whether disk, OOM, or InnoDB caused it.",
   "Check disk and memory before restarting, or it will crash again."],
  ["3306 লিসেনার না থাকা মানে mysqld বন্ধ; লগে ডিস্ক, OOM না InnoDB কারণ ধরা পড়বে।",
   "রিস্টার্টের আগে ডিস্ক ও মেমোরি দেখতে হবে, নইলে আবার ক্র্যাশ করবে।"],
  ["3306 listener na thaka mane mysqld down; log e disk, OOM na InnoDB karon dhora porbe.",
   "Restart er age disk ar memory dekhte hobe, noile abar crash korbe."]),

F("high_load_linux", "linux",
  ["Linux server load average {num}, everything slow on {host}",
   "CPU {pct}% on {svc} server, portal timeouts at peak",
   "Load spiked since {time}, one process eating all CPU",
   "Server swapping heavily, response {ms} ms, users complaining"],
  ["লিনাক্স সার্ভারের লোড {num}, সবকিছু স্লো",
   "{svc} সার্ভারে CPU {pct}%, পোর্টাল টাইমআউট হচ্ছে",
   "{time} থেকে লোড বেড়েছে, একটি প্রসেস সব CPU খাচ্ছে"],
  ["server load {num}, sob slow {host} e",
   "CPU {pct}% {svc} server e, portal timeout kore",
   "load spike {time} theke, ek process sob CPU khacche",
   "swap hocche prochur, response {ms}ms, user complain kore"],
  ["{ts} kernel: CPU soft lockup, load average {num}.00",
   "{ts} app[777]: request timeout after {ms}ms, workers exhausted",
   "{ts} systemd: {svc} watchdog timeout, restarting"],
  ["uptime load {num} {num} {num}, cpu {pct}%, swap used {pct}%, top proc php-fpm",
   "vmstat r={num} wa={pct}%, iowait high, disk {pct}% full"],
  ["Runaway process / worker pool exhausted saturating CPU",
   "Memory pressure causing swap thrashing on {host}",
   "High iowait from failing/slow disk stalling processes",
   "Traffic spike / bot flood overwhelming {svc}"],
  [["uptime",
    "top -b -n 1 | head -20",
    "free -h"],
   ["ps aux --sort=-%cpu | head -15",
    "vmstat 1 5",
    "sudo journalctl -n 50 --no-pager"],
   ["iostat -xz 1 3",
    "ss -s",
    "sudo systemctl status {svc} --no-pager"]],
  ["uptime",
   "top -b -n 1 | head -15",
   "free -h"],
  ["Load far above core count with one process on top identifies the culprit; check swap/iowait before killing anything.",
   "Swap thrashing makes everything slow even with CPU idle."],
  ["কোর সংখ্যার চেয়ে অনেক বেশি লোড আর শীর্ষে একটি প্রসেস মানেই অপরাধী চিহ্নিত।",
   "সোয়াপ থ্র্যাশিংয়ে CPU ফাঁকা থাকলেও সব স্লো হয়।"],
  ["Core er cheye onek beshi load ar top e ek process mane culprit dhora poreche.",
   "Swap thrashing e CPU faka thakleo sob slow hoy."]),

F("port_conflict", "linux",
  ["Service fails: address already in use on port {port}",
   "New app cannot bind {port} on {host}, something already listening",
   "Two services fighting for port {port} after deployment",
   "Bind error 98 starting {svc}, old process still holding port"],
  ["সার্ভিস ব্যর্থ: পোর্ট {port} ইতিমধ্যে ব্যবহৃত হচ্ছে",
   "নতুন অ্যাপ {port} বাইন্ড করতে পারছে না, কিছু শুনছে",
   "ডিপ্লয়ের পর দুটি সার্ভিস পোর্ট {port} নিয়ে লড়ছে"],
  ["address already in use port {port}, service start hoy na",
   "notun app {port} bind korte parche na {host} e",
   "dui service port {port} niye fight kore deployment er por",
   "bind error 98 {svc} start e, purano process port dhore ache"],
  ["{ts} app[888]: listen tcp :{port}: bind: address already in use",
   "{ts} systemd[1]: {svc}.service failed, exit code 1, bind error",
   "{ts} kernel: TCP port {port} already bound by pid {num}"],
  ["ss -tlnp shows :{port} LISTEN pid={num} unknown process, load normal",
   "lsof -i :{port} shows old daemon, new service crash-looping {count} restarts"],
  ["Old/duplicate process still listening on port {port}",
   "Another service (nginx/apache) already bound to {port}",
   "Systemd unit configured with same port as existing daemon",
   "Zombie process holding socket after failed restart"],
  [["ss -tlnp | grep :{port}",
    "sudo lsof -i :{port}",
    "ps aux | grep {svc}"],
   ["sudo fuser -v {port}/tcp",
    "sudo systemctl status {svc} --no-pager",
    "sudo journalctl -u {svc} -n 30 --no-pager"],
   ["ss -tlnp",
    "sudo systemctl list-units --type=service --state=running",
    "curl -v http://127.0.0.1:{port}"]],
  ["ss -tlnp | grep :{port}",
   "curl -I http://127.0.0.1:{port}",
   "sudo systemctl is-active {svc}"],
  ["Bind error 98 means another process owns the port; identify it with ss/lsof before stopping anything.",
   "Crash-looping new service plus an existing listener is a pure port conflict."],
  ["Bind error 98 মানে অন্য প্রসেস পোর্ট দখল করেছে; ss/lsof দিয়ে আগে চিহ্নিত করতে হবে।",
   "নতুন সার্ভিস ক্র্যাশ-লুপ আর পুরনো লিসেনার মানেই পোর্ট কনফ্লিক্ট।"],
  ["Bind error 98 mane onno process port dokhol koreche; ss/lsof diye age identify korte hobe.",
   "Notun service crash-loop ar purano listener mane port conflict."]),

F("wifi_channel_interference", "wifi",
  ["Wi-Fi slow and dropping in {area}, many neighboring APs on channel {ch}",
   "2.4GHz interference severe, clients disconnect near {host}",
   "Speed collapses at peak, channel utilization {pct}%, retries high",
   "Overlapping channels from {count} nearby routers killing throughput"],
  ["{area} তে ওয়াইফাই স্লো ও ছিন্ন হচ্ছে, চ্যানেল {ch} এ অনেক AP",
   "2.4GHz ইন্টারফেরেন্স তীব্র, গ্রাহকরা বিচ্ছিন্ন হচ্ছেন",
   "পিক সময়ে গতি ভেঙে পড়ে, চ্যানেল ব্যবহার {pct}%"],
  ["wifi slow drop kore {area} te, channel {ch} e onek AP",
   "2.4GHz interference beshi, client disconnect hoy {host} er kache",
   "peak e speed collapse, channel utilization {pct}%",
   "ashepashe {count} router overlapping channel e, throughput nai"],
  ["{ts} wireless,info {iface}: channel {ch} utilization {pct}%, retries {num}",
   "{ts} wireless,warning {iface} excessive deauth, interference suspected",
   "{ts} cap,info CAP {host} channel {ch} noise floor -{num}dBm"],
  ["channel {ch} util {pct}% noise -{num}dBm retries {pct}% clients {count}",
   "scan: {count} APs on ch {ch}, signal {dbm}dBm, tx-rate drops to {mbps}Mbps"],
  ["Co-channel interference: too many APs on channel {ch}",
   "Overlapping 2.4GHz channels (not 1/6/11) from neighbors",
   "Channel width 40MHz in crowded band causing collisions",
   "Non-Wi-Fi interference (microwave/CCTV) on 2.4GHz"],
  [["/interface wireless scan {iface} duration=10s",
    "/interface wireless set [find name={iface}] frequency=2437 channel-width=20mhz",
    "/interface wireless registration-table print"],
   ["/caps-man interface print",
    "/interface wireless set [find name={iface}] band=5ghz-a/n/ac frequency=5180",
    "/interface wireless monitor {iface} once"],
   ["/interface wireless print detail where name={iface}",
    "/interface wireless set [find name={iface}] frequency=2412 tx-power=17",
    "/log print where topics~\"wireless\""]],
  ["/interface wireless scan {iface} duration=10s",
   "/interface wireless registration-table print",
   "/ping {gw} count=20"],
  ["High channel utilization with many neighboring APs means interference; moving to a clean 1/6/11 or 5GHz channel restores throughput.",
   "Retries and deauths with strong signal rule out weak coverage."],
  ["অনেক প্রতিবেশী AP আর উচ্চ চ্যানেল ব্যবহার মানেই ইন্টারফেরেন্স; পরিষ্কার চ্যানেল বা 5GHz এ গেলে ঠিক হবে।",
   "শক্তিশালী সিগন্যালেও রিট্রাই মানে কভারেজ নয়, ইন্টারফেরেন্স।"],
  ["Onek neighbor AP ar high channel utilization mane interference; clean channel ba 5GHz e gele thik hobe.",
   "Strong signal eo retry mane coverage na, interference."]),

F("wifi_weak_signal", "wifi",
  ["Wi-Fi signal very weak in far rooms, {dbm} dBm at client {user}",
   "Coverage dead zone in {area} building, clients drop at {dbm} dBm",
   "5GHz signal does not reach upstairs, speed {mbps} Mbps only",
   "AP placed in corner, far users get 1 bar and disconnect"],
  ["দূরের ঘরে ওয়াইফাই সিগন্যাল খুব দুর্বল, {dbm} dBm",
   "{area} ভবনে কভারেজ ডেড জোন, গ্রাহকরা ছিন্ন হচ্ছেন",
   "5GHz সিগন্যাল উপরে পৌঁছায় না, গতি মাত্র {mbps} Mbps"],
  ["wifi signal weak durer room e, {dbm}dBm {user} er kache",
   "coverage dead zone {area} building e, client drop kore",
   "5GHz upore pouchay na, speed {mbps}Mbps matro",
   "AP corner e rakha, durer user 1 bar pay disconnect hoy"],
  ["{ts} wireless,info {mac}@{iface} disconnected, signal {dbm}dBm weak",
   "{ts} wireless,warning {iface} client {user} tx-rate {mbps}Mbps signal {dbm}dBm",
   "{ts} cap,info CAP {host} clients with signal below -80dBm: {count}"],
  ["client {user} signal {dbm}dBm tx {mbps}Mbps retries {pct}% distance far",
   "registration table: {count} clients below -75dBm on {iface}"],
  ["AP too far / walls attenuating signal to {dbm} dBm",
   "TX power set too low or antenna misaligned on {iface}",
   "Only 5GHz enabled, poor wall penetration for far rooms",
   "Single AP covering area needing two APs / mesh"],
  [["/interface wireless registration-table print",
    "/interface wireless set [find name={iface}] tx-power=20",
    "/interface wireless monitor {iface} once"],
   ["/caps-man registration-table print",
    "/interface wireless set [find name={iface}] band=2ghz-b/g/n frequency=2437",
    "/ping {ip} count=20"],
   ["/interface wireless print detail where name={iface}",
    "/caps-man provisioning print",
    "/log print where topics~\"wireless\""]],
  ["/interface wireless registration-table print",
   "/ping {ip} count=20",
   "/interface wireless monitor {iface} once"],
  ["Signal below -75 dBm with low TX rates is a coverage problem; repositioning, 2.4GHz, or an extra AP fixes it.",
   "Drops only in far rooms rule out interference and uplink faults."],
  ["-75 dBm এর নিচে সিগন্যাল মানেই কভারেজ সমস্যা; AP সরানো, 2.4GHz বা অতিরিক্ত AP লাগবে।",
   "শুধু দূরের ঘরে ছিন্ন হওয়া মানে ইন্টারফেরেন্স নয়, কভারেজ।"],
  ["-75dBm er niche signal mane coverage problem; AP sorano, 2.4GHz ba extra AP lagbe.",
   "Shudhu durer room e drop mane interference na, coverage."]),

F("wifi_client_storm", "wifi",
  ["Hundreds of clients hammering one AP in {area}, Wi-Fi unusable",
   "Client storm: {count} devices on single AP {host}, association failures",
   "Event venue Wi-Fi collapsed, {count} phones on one radio",
   "AP CPU {pct}% with {count} clients, everyone disconnecting"],
  ["একটি AP তে শত শত গ্রাহক, ওয়াইফাই ব্যবহারের অযোগ্য",
   "ক্লায়েন্ট স্টর্ম: একটি রেডিওতে {count} ডিভাইস",
   "অনুষ্ঠানস্থলের ওয়াইফাই ভেঙে পড়েছে, {count} ফোন এক AP তে"],
  ["ek AP te {count} client, wifi use kora jay na {area} te",
   "client storm hocche {host} e, association fail kore",
   "event e wifi collapse, {count} phone ek radio te",
   "AP CPU {pct}% {count} client niye, sobai disconnect hoy"],
  ["{ts} wireless,warning {iface}: max clients reached, rejecting {mac}",
   "{ts} wireless,info {iface} association failures {num}/min, clients {count}",
   "{ts} cap,error CAP {host} overloaded, {count} registrations"],
  ["clients={count} on {iface}, channel util {pct}%, assoc failures {num}/min, cpu {pct}%",
   "airtime saturated, avg tx-rate {mbps}Mbps, retries {pct}%"],
  ["Too many clients ({count}) associated to a single AP/radio",
   "No band steering / load balancing across APs",
   "Low basic rates letting slow clients consume all airtime",
   "DHCP pool also exhausted by storm of new devices"],
  [["/interface wireless registration-table print count-only",
    "/interface wireless set [find name={iface}] max-station-count=60",
    "/caps-man manager print"],
   ["/caps-man registration-table print",
    "/interface wireless set [find name={iface}] band=5ghz-a/n/ac",
    "/ip pool print"],
   ["/interface wireless print detail where name={iface}",
    "/caps-man channel print",
    "/log print where topics~\"wireless\""]],
  ["/interface wireless registration-table print count-only",
   "/interface wireless monitor {iface} once",
   "/ping {gw} count=20"],
  ["One radio cannot serve hundreds of clients; capping stations and balancing across APs/bands restores airtime.",
   "Association failures with saturated airtime confirm client overload, not backhaul."],
  ["একটি রেডিও শত শত গ্রাহক সামলাতে পারে না; সীমা ও লোড ব্যালান্সিং লাগবে।",
   "এয়ারটাইম পূর্ণ আর অ্যাসোসিয়েশন ব্যর্থ মানে ক্লায়েন্ট ওভারলোড।"],
  ["Ek radio shoto shoto client samlate pare na; limit ar load balancing lagbe.",
   "Airtime full ar association fail mane client overload."]),

F("fiber_signal_loss", "mikrotik",
  ["Fiber signal very low {dbm} dBm on {iface}, link unstable",
   "ONU/OLT RX power {dbm} dBm in {area}, users dropping",
   "SFP diagnostics show RX {dbm} dBm, TX normal, errors rising",
   "Fiber cut/bend suspected, signal dropped from -18 to {dbm} dBm"],
  ["{iface} এ ফাইবার সিগন্যাল খুব কম {dbm} dBm, লিংক অস্থির",
   "{area} তে ONU RX পাওয়ার {dbm} dBm, গ্রাহকরা ছিন্ন হচ্ছেন",
   "SFP RX {dbm} dBm, এরর বাড়ছে"],
  ["fiber signal low {dbm}dBm {iface} e, link unstable",
   "ONU RX power {dbm}dBm {area} te, user drop kore",
   "SFP RX {dbm}dBm TX normal, error bartese",
   "fiber bend/cut mone hocche, signal -18 theke {dbm} hoye geche"],
  ["{ts} interface,warning {iface} sfp rx-power {dbm}dBm below threshold",
   "{ts} interface,info {iface} link down, optical signal lost",
   "{ts} system,error OLT port PON {num} ONU {user} dying-gasp / LOS"],
  ["sfp rx {dbm}dBm tx -2dBm temp {temp}C, rx-errors {num}, link flaps {count}",
   "ONU rx {dbm}dBm (normal -8..-24), distance far, splitter loss high"],
  ["Dirty/damaged fiber connector causing high optical loss",
   "Bent/kinked patch cord or damaged drop fiber in {area}",
   "Too many splitters / splice loss pushing RX to {dbm} dBm",
   "Failing SFP/ONU optical module on {iface}"],
  [["/interface ethernet monitor {iface} once",
    "/interface ethernet print stats where name={iface}",
    "/log print where message~\"{iface}\""],
   ["/interface print where name={iface}",
    "/tool traceroute {gw}",
    "/ping {gw} count=50"],
   ["/system health print",
    "/interface ethernet set [find name={iface}] auto-negotiation=yes",
    "/interface monitor-traffic {iface} once"]],
  ["/interface ethernet monitor {iface} once",
   "/ping {gw} count=50",
   "/interface ethernet print stats where name={iface}"],
  ["RX power far below the normal -8 to -24 dBm window means optical loss: clean connectors, check bends/splices, then swap SFP/ONU.",
   "TX normal with RX collapsed localizes loss to the incoming fiber path."],
  ["RX পাওয়ার স্বাভাবিক সীমার অনেক নিচে মানে অপটিক্যাল লস; কানেক্টর পরিষ্কার ও বাঁক পরীক্ষা করতে হবে।",
   "TX ঠিক কিন্তু RX ভেঙে পড়া মানে আসা ফাইবার পথে লস।"],
  ["RX power normal range er onek niche mane optical loss; connector clean ar bend check korte hobe.",
   "TX thik kintu RX collapse mane incoming fiber path e loss."]),

F("bgp_peer_down", "mikrotik",
  ["BGP session to upstream AS{asn} down, routes withdrawn since {time}",
   "BGP peer {pubip} stuck in Active/Connect, no prefixes received",
   "Internet slow/rerouted, BGP to one upstream flapping every {mins} minutes",
   "Default route via BGP disappeared, {count} prefixes gone from table"],
  ["আপস্ট্রিম AS{asn} এর সাথে BGP সেশন ডাউন, রুট উঠে গেছে",
   "BGP পিয়ার {pubip} Active অবস্থায় আটকে আছে, প্রিফিক্স আসছে না",
   "BGP বারবার ফ্ল্যাপ করছে, ইন্টারনেট স্লো হয়ে গেছে"],
  ["BGP peer down AS{asn} er shathe, route chole geche {time} theke",
   "BGP session Active e atke ache {pubip}, prefix ashe na",
   "upstream BGP flap kore {mins} minute por por, net slow",
   "BGP default route nai, {count} prefix table theke gayeb"],
  ["{ts} route,bgp,error BGP session to {pubip} AS{asn} terminated: hold timer expired",
   "{ts} route,bgp,warning peer {pubip} state Active, TCP connect to port 179 failed",
   "{ts} route,bgp,info session {pubip} established, prefixes received {count} then withdrawn"],
  ["bgp peers: 1 established 1 active, prefixes={count} (was much higher), peer {pubip} AS{asn}",
   "bgp session uptime {mins}m, flaps today={num}, best path via backup only"],
  ["Upstream BGP peer {pubip} (AS{asn}) unreachable / TCP 179 blocked",
   "BGP MD5 password or remote-AS mismatch with peer AS{asn}",
   "Hold-timer expiry from congested/lossy link to peer {pubip}",
   "Max-prefix limit or route-filter rejecting session to AS{asn}"],
  [["/routing bgp session print",
    "/routing bgp connection print detail where remote.address={pubip}",
    "/ping {pubip} count=10"],
   ["/ip firewall filter print where dst-port=179",
    "/routing bgp connection set [find remote.address={pubip}] disabled=no",
    "/log print where topics~\"bgp\""],
   ["/routing route print count-only where bgp",
    "/tool traceroute {pubip}",
    "/routing bgp session print detail"]],
  ["/routing bgp session print where remote.address={pubip}",
   "/routing route print count-only where bgp",
   "/ping {pubip} count=10"],
  ["Prefixes withdrawn with the session in Active means TCP 179 reachability, AS/password, or hold-timer failure toward the peer; check session state before touching filters.",
   "Traffic surviving on the backup path while one peer flaps points at that peer/link, not local routing."],
  ["সেশন Active আর প্রিফিক্স উঠে যাওয়া মানে পিয়ারের দিকে TCP 179, AS/পাসওয়ার্ড বা হোল্ড-টাইমারের সমস্যা।",
   "ব্যাকআপ পথে ট্রাফিক চললেও এক পিয়ার ফ্ল্যাপ করলে সমস্যা ওই লিংকেই।"],
  ["Session Active ar prefix chole jawa mane peer er dike TCP 179, AS/password ba hold-timer problem.",
   "Backup path e traffic cholleo ek peer flap korle somossa oi link ei."]),

F("ospf_adjacency", "mikrotik",
  ["OSPF neighbor on {iface} stuck in ExStart/2-Way, routes missing",
   "OSPF adjacency to {gw} drops every {mins} minutes, area routes flap",
   "New router {host} not forming OSPF adjacency on {iface}",
   "Internal subnets unreachable, OSPF neighbor count dropped to zero"],
  ["{iface} এ OSPF নেইবার ExStart অবস্থায় আটকে আছে, রুট নেই",
   "{gw} এর সাথে OSPF অ্যাডজেসেন্সি বারবার ভেঙে যাচ্ছে",
   "নতুন রাউটার {host} OSPF অ্যাডজেসেন্সি তৈরি করতে পারছে না"],
  ["OSPF neighbor ExStart e atke ache {iface} e, route ashe na",
   "OSPF adjacency venge jay {mins} minute por por {gw} er shathe",
   "notun router {host} OSPF neighbor hocche na",
   "internal subnet reach hoy na, OSPF neighbor zero"],
  ["{ts} route,ospf,warning neighbor {gw} on {iface} state ExStart, MTU mismatch suspected",
   "{ts} route,ospf,error adjacency to {gw} down: dead timer expired",
   "{ts} route,ospf,info neighbor {gw} 2-Way, DR election not completing"],
  ["ospf neighbors={num} full=0 exstart={count}, interface {iface} mtu={mtu}",
   "ospf routes={num}, adjacency flaps today={count}, hello interval mismatch on {iface}"],
  ["MTU mismatch on {iface} stalling OSPF database exchange (ExStart)",
   "Hello/dead timer or area ID mismatch with neighbor {gw}",
   "OSPF authentication (MD5 key) mismatch on {iface}",
   "Network type / DR-BDR priority issue keeping neighbor in 2-Way"],
  [["/routing ospf neighbor print",
    "/routing ospf interface print detail where interface={iface}",
    "/interface print where name={iface}"],
   ["/routing ospf instance print",
    "/ping {gw} count=10",
    "/log print where topics~\"ospf\""],
   ["/routing ospf neighbor print detail",
    "/interface set [find name={iface}] mtu=1500",
    "/routing ospf area print"]],
  ["/routing ospf neighbor print where address={gw}",
   "/routing route print count-only where ospf",
   "/ping {gw} count=10"],
  ["ExStart stall is classic MTU mismatch; 2-Way stall points to DR election/network type. Compare both ends' OSPF interface settings.",
   "Adjacency dying on dead-timer expiry means hellos are lost, filtered, or timers differ."],
  ["ExStart এ আটকানো মানেই সাধারণত MTU অমিল; 2-Way মানে DR ইলেকশনের সমস্যা।",
   "ডেড-টাইমারে অ্যাডজেসেন্সি ভাঙা মানে হ্যালো হারাচ্ছে বা টাইমার মিলছে না।"],
  ["ExStart e atkano mane sadharonoto MTU mismatch; 2-Way mane DR election problem.",
   "Dead-timer e adjacency vanga mane hello haracche ba timer milche na."]),

F("vlan_mismatch", "mikrotik",
  ["Clients on VLAN {vlan} get no IP after switch change in {area}",
   "PPPoE on {iface} works on VLAN {vlan} but not tagged VLAN {vlan2}",
   "New POP {host} reachable untagged, VLAN {vlan} traffic black-holed",
   "Some buildings online, VLAN {vlan} segment completely dead since {time}"],
  ["সুইচ বদলের পর VLAN {vlan} এর গ্রাহকরা আইপি পাচ্ছেন না",
   "VLAN {vlan} ঠিক আছে কিন্তু VLAN {vlan2} ট্যাগড ট্রাফিক যাচ্ছে না",
   "{host} আনট্যাগডে পাওয়া যায়, VLAN {vlan} সম্পূর্ণ বন্ধ"],
  ["VLAN {vlan} er client IP pay na switch change er por {area} te",
   "VLAN {vlan} chole kintu {vlan2} tagged traffic jay na",
   "notun POP {host} untagged e pay, VLAN {vlan} blackhole",
   "kichu building online, VLAN {vlan} segment puro dead {time} theke"],
  ["{ts} interface,info vlan{vlan} link up, no DHCP offers seen on tagged port {iface}",
   "{ts} dhcp,warning no requests received on vlan{vlan}, requests arriving untagged on {iface}",
   "{ts} bridge,warning vlan{vlan} not in bridge vlan table for port {iface}"],
  ["bridge vlan table: vlan {vlan} tagged ports missing {iface}, hosts learned={num} on wrong vlan",
   "dhcp leases vlan{vlan}=0, vlan{vlan2} leases={count}, pppoe discovery only on untagged"],
  ["VLAN ID mismatch: router expects {vlan}, switch tags {vlan2}",
   "Trunk port {iface} missing VLAN {vlan} in bridge VLAN table",
   "Access port PVID wrong, clients landing on untagged/wrong VLAN",
   "VLAN interface bound to wrong parent interface (not {iface})"],
  [["/interface vlan print",
    "/interface bridge vlan print",
    "/interface bridge port print where interface={iface}"],
   ["/interface vlan print detail where vlan-id={vlan}",
    "/interface bridge vlan add bridge=bridge1 tagged={iface} vlan-ids={vlan}",
    "/ip dhcp-server print"],
   ["/interface bridge host print count-only",
    "/tool sniffer quick interface={iface} vlan-id={vlan}",
    "/log print where topics~\"dhcp\""]],
  ["/interface bridge vlan print where vlan-ids~\"{vlan}\"",
   "/ip dhcp-server lease print count-only",
   "/ping {gw} count=5"],
  ["Untagged works but one tagged segment is dead, so the VLAN ID/trunk table disagrees between switch and router; align IDs and tagged ports.",
   "DHCP requests arriving untagged prove the access port PVID/tagging is wrong, not the DHCP server."],
  ["আনট্যাগড চললেও একটি ট্যাগড সেগমেন্ট বন্ধ মানে সুইচ ও রাউটারে VLAN ID মিলছে না।",
   "DHCP অনুরোধ আনট্যাগডে আসা মানে পোর্টের PVID/ট্যাগিং ভুল।"],
  ["Untagged cholleo ekta tagged segment dead mane switch ar router e VLAN ID milche na.",
   "DHCP request untagged e asha mane port er PVID/tagging vul."]),

F("mtu_blackhole", "mikrotik",
  ["Small pings work, large packets/websites hang, VPN tunnel {iface} up but apps freeze",
   "Some sites load half then stall in {area}, speed test fails to start",
   "PPPoE users: chat works, file upload and banking sites hang since {time}",
   "Ping {gw} size 1500 fails, size {mtu} works, browsing broken"],
  ["ছোট পিং চলে, বড় প্যাকেট/ওয়েবসাইট আটকে যায়, অ্যাপ ফ্রিজ করে",
   "কিছু সাইট অর্ধেক লোড হয়ে আটকে থাকে {area} তে",
   "চ্যাট চলে কিন্তু আপলোড ও ব্যাংকিং সাইট আটকে যায়"],
  ["choto ping chole boro packet atke jay, website half load hoy",
   "kichu site load hoye stall kore {area} te, speed test start hoy na",
   "chat chole file upload hang kore, banking site khole na",
   "ping size 1500 fail, {mtu} size e chole, browsing vanga"],
  ["{ts} firewall,info forward drop icmp fragmentation-needed filtered src {ip}",
   "{ts} interface,info {iface} mtu {mtu}, pppoe session negotiated mru 1492",
   "{ts} system,warning tcp retransmissions high on {iface}, large segments timing out"],
  ["ping size=1472 do-not-fragment: 100% loss; size={mtu}: ok {ping_ok}ms; tcp retrans={num}",
   "iface {iface} mtu={mtu}, mss clamping absent, upload stalls at {mbps}Mbps"],
  ["Path MTU black hole: ICMP fragmentation-needed blocked, large packets silently dropped",
   "PPPoE/tunnel overhead not accounted, interface MTU {mtu} too large for path",
   "Missing TCP MSS clamping on {iface} for tunnel/PPPoE clients",
   "Upstream link MTU smaller than configured {mtu} on {iface}"],
  [["/ping {gw} size=1472 do-not-fragment count=5",
    "/ping {gw} size={mtu} do-not-fragment count=5",
    "/interface print where name={iface}"],
   ["/ip firewall mangle add chain=forward protocol=tcp tcp-flags=syn action=change-mss new-mss=clamp-to-pmtu out-interface={wan}",
    "/interface set [find name={iface}] mtu=1492",
    "/ping 8.8.8.8 size=1472 do-not-fragment count=5"],
   ["/ip firewall filter print where protocol=icmp",
    "/interface pppoe-client print detail",
    "/tool traceroute {gw}"]],
  ["/ping {gw} size=1472 do-not-fragment count=5",
   "/interface print where name={iface}",
   "/ip firewall mangle print stats"],
  ["Small packets pass and large ones vanish: a PMTU black hole. Clamp MSS to PMTU and set tunnel MTU correctly instead of blaming bandwidth.",
   "Half-loading pages with working chat is the textbook MTU signature, not congestion."],
  ["ছোট প্যাকেট গেলেও বড় প্যাকেট হারানো মানেই PMTU ব্ল্যাকহোল; MSS ক্ল্যাম্প করতে হবে।",
   "চ্যাট চললেও পেজ অর্ধেক লোড হওয়া MTU সমস্যার লক্ষণ, কনজেশনের নয়।"],
  ["Choto packet geleo boro packet harano mane PMTU blackhole; MSS clamp korte hobe.",
   "Chat cholleo page half load howa MTU problem er lokkhon, congestion na."]),

F("dns_cache_poisoning_suspect", "mikrotik",
  ["Some domains resolve to wrong IPs in {area}, banking site IP looks fake",
   "DNS answers from router differ from 8.8.8.8 for same domain, users redirected",
   "Router DNS cache has suspicious entries, TTL huge, sites opening wrong pages",
   "Clients get {pubip} for a known domain that should resolve elsewhere"],
  ["কিছু ডোমেইন ভুল আইপিতে যাচ্ছে {area} তে, ব্যাংকিং সাইটের আইপি সন্দেহজনক",
   "রাউটারের DNS উত্তর 8.8.8.8 এর সাথে মিলছে না, গ্রাহকরা অন্য পেজে যাচ্ছেন",
   "DNS ক্যাশে সন্দেহজনক এন্ট্রি, ভুল পেজ খুলছে"],
  ["kichu domain vul IP te jacche {area} te, banking site IP fake mone hoy",
   "router DNS answer 8.8.8.8 er shathe mile na, user redirect hocche",
   "DNS cache e suspicious entry, TTL onek boro, vul page khole",
   "known domain {pubip} te resolve hocche, howar kotha na"],
  ["{ts} dns,warning cache entry for domain answered {pubip} ttl=86400 from upstream {gw}",
   "{ts} dns,error reply from unexpected server {pubip} for query from {ip}",
   "{ts} firewall,info udp 53 reply src {pubip} not in configured dns servers"],
  ["dns cache entries={num}, mismatched answers vs 8.8.8.8: {count} domains, upstream={gw}",
   "allow-remote-requests=yes, open resolver queries from internet={num}/hour"],
  ["Suspected DNS cache poisoning via spoofed upstream replies",
   "Rogue/static DNS entry or compromised upstream resolver {gw}",
   "Open resolver (allow-remote-requests) abused from internet",
   "DHCP handing clients an attacker/rogue DNS server"],
  [["/ip dns print",
    "/ip dns cache print",
    "/resolve example.com server=8.8.8.8"],
   ["/ip dns set servers=8.8.8.8,1.1.1.1 allow-remote-requests=no",
    "/ip dns cache flush",
    "/ip dhcp-server network print"],
   ["/ip dns static print",
    "/ip firewall filter print where dst-port=53",
    "/log print where topics~\"dns\""]],
  ["/resolve example.com",
   "/resolve example.com server=8.8.8.8",
   "/ip dns cache print count-only"],
  ["Answers disagreeing with a trusted resolver and replies from unconfigured servers indicate poisoning/rogue DNS; flush cache, pin trusted upstreams, and close the open resolver. Treat as suspect until verified, and warn users off banking sites meanwhile.",
   "Wrong-IP answers with huge TTLs are not an outage; they are an integrity problem, so verify against 8.8.8.8 before trusting the cache."],
  ["বিশ্বস্ত রিজলভারের সাথে উত্তর না মেলা মানে ক্যাশ পয়জনিংয়ের সন্দেহ; ক্যাশ খালি করে বিশ্বস্ত আপস্ট্রিম দিতে হবে।",
   "ভুল আইপি আর বিশাল TTL বিভ্রাট নয়, এটি অখণ্ডতার সমস্যা; যাচাই না করে বিশ্বাস করা যাবে না।"],
  ["Trusted resolver er shathe answer na mila mane cache poisoning suspect; cache flush kore trusted upstream dite hobe.",
   "Vul IP ar huge TTL outage na, integrity problem; verify na kore trust kora jabe na."]),
]

FAULT_SLUGS = [f["slug"] for f in FAULTS]

# --------------------------------------------------------------------------
# Input construction
# --------------------------------------------------------------------------
# Context suffixes per language (multiply phrasing diversity)
SUFFIX = {
    "en": ["", " ({count} users affected in {area})",
           " Reported at {time} from {area}.",
           " Severity: {sev}. Host: {host}.",
           " Started around {time}, area {area}, {count} customers impacted.",
           " Device: {model}. Please diagnose.",
           " Ticket from {area} NOC, priority {sev}.",
           " Customer count affected: {count}."],
    "bn": ["", " ({area} এলাকায় {count} জন গ্রাহক ক্ষতিগ্রস্ত)",
           " {time} এ {area} থেকে রিপোর্ট এসেছে।",
           " তীব্রতা: {sev}। হোস্ট: {host}।",
           " ডিভাইস: {model}। অনুগ্রহ করে নির্ণয় করুন।",
           " প্রায় {count} জন গ্রাহক প্রভাবিত।"],
    "banglish": ["", " ({area} te {count} user affected)",
                 " {time} theke report ashtese {area} theke.",
                 " Severity {sev}, host {host}.",
                 " Device {model}, please diagnose koren.",
                 " Pray {count} customer impacted.",
                 " NOC ticket, priority {sev}."],
}
QUESTION_PREFIX = {
    "en": ["Why is this happening? ", "What is wrong here? ",
           "Operator question: ", "Please check: ", ""],
    "bn": ["কেন এমন হচ্ছে? ", "সমস্যাটা কী? ", "অনুগ্রহ করে দেখুন: ", ""],
    "banglish": ["keno emon hocche? ", "problem ta ki? ", "check koren please: ",
                 "ki somossa bujhtesi na, ", ""],
}
LOG_PREFIX = {
    "en": ["Log from {host} ({model}): ", "Router log: ", "Syslog {host}: ", ""],
    "bn": ["{host} এর লগ: ", "রাউটার লগ: ", ""],
    "banglish": ["{host} er log: ", "router log dekhen: ", "log e eta ashe: ", ""],
}
METRIC_PREFIX = {
    "en": ["Metrics snapshot {host}: ", "Monitoring alert ({sev}): ", "Stats: ", ""],
    "bn": ["{host} এর মেট্রিক্স: ", "মনিটরিং অ্যালার্ট ({sev}): ", ""],
    "banglish": ["metrics snapshot {host}: ", "monitoring alert ({sev}): ",
                 "stats dekhen: ", ""],
}
LANG_WEIGHTS = [("en", 0.50), ("bn", 0.20), ("banglish", 0.30)]
# Exact quotas (not just probabilities): counts are round(weight*n) with the
# remainder folded into "symptom", so type mix is deterministic per --n.
# identity = 500/60000 at the default size.
TYPE_WEIGHTS = [("symptom", 0.241667), ("question", 0.08),
                ("ambiguous", 0.10), ("log", 0.15), ("metrics", 0.12),
                ("chain", 0.12), ("multi_turn", 0.13), ("negative", 0.05),
                ("identity", 0.008333)]

# Metrics-threshold line per fault: observed value vs explicit threshold.
THRESHOLD_LINES = {
    "pppoe_auth_failure": "auth failures {num}/hour for user {user} (threshold >10/hour), other users normal",
    "pppoe_server_down": "active PPPoE sessions 0, was {count} (threshold: drop >50% in 5 min)",
    "dhcp_pool_exhausted": "DHCP leases {lease_used}/254 = {pct}% pool used (threshold 90%), free leases near 0",
    "nat_masquerade_missing": "srcnat rules 0, client egress {num} flows untranslated (threshold: any untranslated LAN flow)",
    "queue_bandwidth_saturation": "queue drops {drops} in 10 min (threshold >1000), wan {wan} at {pct}% capacity, latency {ms}ms",
    "hotspot_login_failure": "hotspot login failures {num}/hour, active hotspot users 0 of {count} hosts (threshold >20 failures/hour)",
    "radius_auth_failure": "RADIUS timeouts {num}, responses 0/{count} requests (threshold: response rate <95%)",
    "interface_flapping": "interface {iface} link-downs {num} in last hour (threshold >3/hour), rx-errors rising",
    "router_cpu_overload": "router CPU {cpu_hi}% sustained {mins} min (threshold 85%), sessions {count}",
    "router_memory_exhaustion": "free memory {num}KiB, memory used {pct}% and falling daily (threshold 90% used)",
    "dns_failure": "DNS query failures {count}/{num} (threshold >5% failure), ping 8.8.8.8 ok {ping_ok}ms",
    "uplink_down": "wan {wan} rx 0 bps for {mins} min, default route inactive (threshold: rx=0 >2 min)",
    "ip_conflict": "ARP flips for {ip}: {num}/hour between two MACs (threshold >2/hour), drops {count}",
    "arp_issue": "incomplete ARP entries {count} on {iface} (threshold >5), ping {ip} 100% loss",
    "firewall_misconfig": "forward drop counter +{count}/min since rule change (threshold: sudden drop-rate spike)",
    "ntp_clock_drift": "clock offset {num} min, ntp synchronized=no (threshold offset >60s)",
    "firmware_bug": "watchdog reboots {num} in {days} days since upgrade (threshold: any watchdog reboot)",
    "nginx_down": "nginx workers 0, http 502/connection-refused {count}/min on port {port} (threshold: any sustained 5xx)",
    "apache_down": "apache processes 0, port {port} not listening, error log AH00526 (threshold: service down)",
    "disk_full": "disk usage {pct}% on /var, free space near 0 (threshold 90%), logs failing to write",
    "mysql_down": "mysql connections 0/{count}, service inactive, error log crash entries {num} (threshold: service down)",
    "high_load_linux": "load average {num} on few cores, cpu {cpu_hi}%, iowait high (threshold load >2x cores)",
    "port_conflict": "port {port} already bound by another process, service restarts {count} (threshold: bind failure)",
    "wifi_channel_interference": "{count} APs on channel {ch}, retry rate {pct}%, throughput {mbps}Mbps (threshold retry >30%)",
    "wifi_weak_signal": "client signal {rx_low} dBm (threshold -75 dBm), tx-rate {mbps}Mbps, disconnects {num}/hour",
    "wifi_client_storm": "associated clients {count} on one AP, auth attempts {num}/min (threshold >60 clients/AP)",
    "fiber_signal_loss": "fiber RX {rx_low} dBm (normal -8..-24 dBm, threshold -27 dBm), rx-errors {num}",
    "bgp_peer_down": "BGP peer {pubip} AS{asn} state Active, prefixes {count} and falling, flaps {num}/day (threshold: session not Established)",
    "ospf_adjacency": "OSPF neighbors full=0, stuck ExStart/2-Way {mins} min on {iface} mtu {mtu} (threshold: adjacency not Full >2 min)",
    "vlan_mismatch": "VLAN {vlan} leases 0, untagged leases {count} on {iface} (threshold: tagged segment zero leases)",
    "mtu_blackhole": "ping size 1472 DF 100% loss, size {mtu} ok {ping_ok}ms, tcp retransmissions {num} (threshold: large-packet loss)",
    "dns_cache_poisoning_suspect": "DNS answers mismatching 8.8.8.8 for {count} domains, suspicious TTL 86400, replies from unconfigured {pubip}",
}

# Plausible decoy faults for ambiguous examples (operator's first guesses).
DECOYS = {
    "dns_failure": ["uplink_down", "nat_masquerade_missing", "dns_cache_poisoning_suspect"],
    "dns_cache_poisoning_suspect": ["dns_failure", "firewall_misconfig"],
    "uplink_down": ["bgp_peer_down", "fiber_signal_loss", "interface_flapping"],
    "bgp_peer_down": ["uplink_down", "firewall_misconfig"],
    "nat_masquerade_missing": ["firewall_misconfig", "dns_failure", "uplink_down"],
    "firewall_misconfig": ["nat_masquerade_missing", "uplink_down"],
    "dhcp_pool_exhausted": ["vlan_mismatch", "ip_conflict", "wifi_client_storm"],
    "vlan_mismatch": ["dhcp_pool_exhausted", "arp_issue"],
    "ip_conflict": ["arp_issue", "dhcp_pool_exhausted"],
    "arp_issue": ["ip_conflict", "vlan_mismatch"],
    "pppoe_auth_failure": ["radius_auth_failure", "pppoe_server_down"],
    "radius_auth_failure": ["pppoe_auth_failure", "hotspot_login_failure"],
    "pppoe_server_down": ["interface_flapping", "router_cpu_overload"],
    "queue_bandwidth_saturation": ["router_cpu_overload", "mtu_blackhole", "wifi_channel_interference"],
    "mtu_blackhole": ["queue_bandwidth_saturation", "firewall_misconfig"],
    "router_cpu_overload": ["queue_bandwidth_saturation", "router_memory_exhaustion"],
    "fiber_signal_loss": ["interface_flapping", "uplink_down"],
    "interface_flapping": ["fiber_signal_loss", "firmware_bug"],
    "wifi_weak_signal": ["wifi_channel_interference", "wifi_client_storm"],
    "wifi_channel_interference": ["wifi_weak_signal", "queue_bandwidth_saturation"],
    "disk_full": ["mysql_down", "nginx_down", "high_load_linux"],
    "mysql_down": ["disk_full", "high_load_linux", "port_conflict"],
    "nginx_down": ["apache_down", "port_conflict", "disk_full"],
    "apache_down": ["nginx_down", "port_conflict"],
    "ospf_adjacency": ["mtu_blackhole", "interface_flapping"],
    "hotspot_login_failure": ["radius_auth_failure", "dhcp_pool_exhausted"],
}
DEFAULT_DECOYS = ["uplink_down", "dns_failure", "router_cpu_overload",
                  "interface_flapping", "firewall_misconfig"]

# Realistic incident chains: (first fault, second fault after partial fix).
CHAIN_PAIRS = [
    ("uplink_down", "dns_failure"), ("fiber_signal_loss", "interface_flapping"),
    ("interface_flapping", "pppoe_server_down"),
    ("dhcp_pool_exhausted", "ip_conflict"), ("vlan_mismatch", "dhcp_pool_exhausted"),
    ("radius_auth_failure", "pppoe_auth_failure"),
    ("nat_masquerade_missing", "firewall_misconfig"),
    ("router_cpu_overload", "queue_bandwidth_saturation"),
    ("router_memory_exhaustion", "pppoe_server_down"),
    ("bgp_peer_down", "queue_bandwidth_saturation"),
    ("bgp_peer_down", "dns_failure"), ("mtu_blackhole", "queue_bandwidth_saturation"),
    ("dns_failure", "dns_cache_poisoning_suspect"),
    ("arp_issue", "ip_conflict"), ("firmware_bug", "interface_flapping"),
    ("ntp_clock_drift", "radius_auth_failure"),
    ("hotspot_login_failure", "radius_auth_failure"),
    ("disk_full", "mysql_down"), ("disk_full", "nginx_down"),
    ("disk_full", "apache_down"), ("high_load_linux", "mysql_down"),
    ("port_conflict", "nginx_down"), ("port_conflict", "apache_down"),
    ("wifi_channel_interference", "wifi_weak_signal"),
    ("wifi_client_storm", "dhcp_pool_exhausted"),
    ("wifi_weak_signal", "wifi_client_storm"),
    ("ospf_adjacency", "uplink_down"), ("pppoe_server_down", "radius_auth_failure"),
]
FAULT_BY_SLUG = {f["slug"]: f for f in FAULTS}

AMBIGUOUS_TMPL = {
    "en": ["Ambiguous report from {area}: users say internet is bad. Could be {cand1} or {cand2}? Discriminating clue: {clue}",
           "Hard case at {host}: first guess was {cand1}, second guess {cand2}. But note: {clue}",
           "Ticket {ticket} ({area}, {sev}): symptoms overlap {cand1} and {cand2}. Key detail: {clue}",
           "Not sure if this is {cand1} or {cand2} at {host}. What we verified: {clue}"],
    "bn": ["{area} থেকে অস্পষ্ট রিপোর্ট: {cand1} নাকি {cand2} বোঝা যাচ্ছে না। মূল সূত্র: {clue}",
           "{host} এ কঠিন কেস: প্রথমে {cand1}, পরে {cand2} মনে হয়েছিল। কিন্তু লক্ষ করুন: {clue}",
           "টিকিট {ticket}: লক্ষণ {cand1} ও {cand2} দুটোর সাথেই মেলে। মূল তথ্য: {clue}"],
    "banglish": ["ambiguous report {area} theke: {cand1} naki {cand2} bujha jacche na. Main clue: {clue}",
                 "hard case {host} e: first e {cand1}, pore {cand2} mone hoise. Kintu note koren: {clue}",
                 "ticket {ticket}: symptom {cand1} ar {cand2} duitar shathei mile. Key detail: {clue}"],
}

CHAIN_TMPL = {
    "en": ["Incident chain at {host} ({area}): first, {first}. We applied a partial fix ({partial}) and service partly returned. Now a second problem: {second}",
           "Ticket {ticket} timeline: {first} Then after partial fix ({partial}), users report: {second}",
           "Two-stage incident in {area}: stage 1: {first} Partial fix done: {partial}. Stage 2 now: {second}"],
    "bn": ["{host} এ ধারাবাহিক ঘটনা: প্রথমে {first} আংশিক সমাধান ({partial}) এর পর সেবা কিছুটা ফিরেছে। এখন দ্বিতীয় সমস্যা: {second}",
           "টিকিট {ticket}: প্রথমে {first} আংশিক ঠিক করার পর ({partial}) এখন: {second}"],
    "banglish": ["incident chain {host} e ({area}): first e {first} Partial fix ({partial}) dewar por service kichuta fireche. Ekhon second problem: {second}",
                 "ticket {ticket} timeline: {first} Tarpor partial fix ({partial}) er por user bolche: {second}"],
}
PARTIAL_FIX = {
    "en": ["restarted the service", "swapped the patch cord", "failed over to backup link",
           "cleared cache and stale sessions", "moved users to a spare port",
           "applied a temporary workaround rule", "re-seated the SFP/module"],
    "bn": ["সার্ভিস রিস্টার্ট করা হয়েছে", "প্যাচ কর্ড বদলানো হয়েছে", "ব্যাকআপ লিংকে নেওয়া হয়েছে",
           "ক্যাশ ও পুরনো সেশন পরিষ্কার করা হয়েছে", "স্পেয়ার পোর্টে নেওয়া হয়েছে"],
    "banglish": ["service restart deya hoise", "patch cord change kora hoise",
                 "backup link e neya hoise", "cache ar stale session clear kora hoise",
                 "spare port e move kora hoise", "temporary workaround rule deya hoise"],
}

FOLLOWUP_Q = {
    "en": ["What does the router log show around that time?",
           "Can you share the current metrics / counters?",
           "Is it all users or only some? Any recent config change?",
           "What exactly do clients see - IP, gateway ping, DNS?",
           "Since when, and how many users are affected?"],
    "bn": ["ওই সময়ের রাউটার লগে কী দেখাচ্ছে?",
           "বর্তমান মেট্রিক্স/কাউন্টার পাঠাতে পারবেন?",
           "সব গ্রাহক নাকি কয়েকজন? সম্প্রতি কনফিগ বদল হয়েছে?",
           "গ্রাহকরা ঠিক কী দেখছেন - আইপি, গেটওয়ে পিং, DNS?"],
    "banglish": ["oi somoy router log e ki dekhacche?",
                 "current metrics/counter pathate parben?",
                 "sob user naki koyekjon? recent config change hoise?",
                 "client ra thik ki dekhe - IP, gateway ping, DNS?"],
}
FOLLOWUP_FINAL = {
    "en": ["What should I do now?", "Please give the fix steps.",
           "Diagnosis and fix please."],
    "bn": ["এখন কী করব?", "সমাধানের ধাপগুলো দিন।"],
    "banglish": ["ekhon ki korbo?", "fix steps den please."],
}

# Generic context log lines (must not contradict the fault itself).
CONTEXT_LOG = {
    "mikrotik": ["{ts} system,info,account user admin logged in from {ip} via winbox",
                 "{ts} dhcp,info dhcp1 assigned {ip} to {mac}",
                 "{ts} system,info backup saved by admin",
                 "{ts} pppoe,info PPPoE connection established from {mac}"],
    "linux": ["{ts} systemd[1]: Started Daily apt download activities.",
              "{ts} CRON[{num}]: (root) CMD (run-parts /etc/cron.hourly)",
              "{ts} systemd[1]: Started Session {num} of user admin."],
    "wifi": ["{ts} caps,info client {mac} connected to {iface}, signal {signal_ok}dBm",
             "{ts} caps,info {iface} channel {ch} selected, scan complete"],
}

# Healthy-state (negative) scenarios: values stay inside normal thresholds.
NEGATIVE_TMPL = {
    "en": ["Health check {host}: CPU {cpu_ok}%, memory {mem_ok}%, uplink {mbps}Mbps, ping {ping_ok}ms, packet loss 0%. Any action needed?",
           "Monitoring snapshot {area}: DHCP leases {lease_ok}/254, queue drops 0, signal {signal_ok} dBm, {count} users online happy. Problem?",
           "Log review {host}: {ts} system,info backup completed; {ts} dhcp,info lease {ip} bound. Users report normal speed. Diagnose?",
           "Evening peak at {host}: CPU {cpu_ok}%, latency {ping_ok}ms, no drops, BGP/OSPF stable, DNS resolving. Should we change anything?",
           "Customer {user} asks if {signal_ok} dBm Wi-Fi signal and {ping_ok}ms ping is a problem. Speed test {mbps}Mbps as per package."],
    "bn": ["স্বাস্থ্য পরীক্ষা {host}: CPU {cpu_ok}%, মেমোরি {mem_ok}%, পিং {ping_ok}ms, প্যাকেট লস ০%। কোনো ব্যবস্থা দরকার?",
           "মনিটরিং {area}: DHCP লিজ {lease_ok}/254, কিউ ড্রপ ০, সিগন্যাল {signal_ok} dBm, {count} জন গ্রাহক সন্তুষ্ট। সমস্যা আছে?",
           "{host} এ সন্ধ্যার পিক: CPU {cpu_ok}%, লেটেন্সি {ping_ok}ms, ড্রপ নেই, DNS ঠিক। কিছু বদলাতে হবে?"],
    "banglish": ["health check {host}: CPU {cpu_ok}%, memory {mem_ok}%, ping {ping_ok}ms, loss 0%. Kono action lagbe?",
                 "monitoring {area}: lease {lease_ok}/254, queue drop 0, signal {signal_ok}dBm, {count} user happy. Problem ache?",
                 "customer {user} jante chay {signal_ok}dBm signal ar {ping_ok}ms ping problem naki. Speed package onujayi {mbps}Mbps."],
}
NEGATIVE_OUTPUT = {
    "en": ("No fault detected; all reported values are inside normal thresholds",
           "No action needed; continue monitoring",
           "CPU, memory, latency, signal and lease counts are all within healthy limits, so changing config would only add risk."),
    "bn": ("কোনো ত্রুটি পাওয়া যায়নি; সব মান স্বাভাবিক সীমার মধ্যে",
           "কোনো ব্যবস্থা দরকার নেই; মনিটরিং চালিয়ে যান",
           "CPU, মেমোরি, লেটেন্সি, সিগন্যাল ও লিজ সবই সুস্থ সীমায় আছে, তাই কনফিগ বদলালে শুধু ঝুঁকি বাড়বে।"),
    "banglish": ("Kono fault nai; sob value normal threshold er moddhe",
                 "Kono action lagbe na; monitoring chaliye jan",
                 "CPU, memory, latency, signal ar lease sob healthy limit e ache, config change korle shudhu risk barbe."),
}
NEGATIVE_VERIFY = {
    "mikrotik": "/system resource print",
    "linux": "uptime && df -h / && free -m",
    "wifi": "/interface wireless registration-table print count-only",
}

# --------------------------------------------------------------------------
# Identity examples. Exact identity data (user-supplied):
#   Name: NetSathi v2.0
#   Develop and design: Shiboshree Roy
# Answers must never claim another maker/company/model origin.
# --------------------------------------------------------------------------
IDENTITY_EXACT = "Name: NetSathi v2.0\nDevelop and design: Shiboshree Roy"
IDENTITY_Q = {
    "name": {
        "en": ["What is your name?", "Who are you?", "Your name please?",
               "What should I call you?", "Introduce yourself."],
        "bn": ["তোমার নাম কী?", "তুমি কে?", "আপনার নাম কী?", "নিজের পরিচয় দাও।"],
        "banglish": ["tomar nam ki?", "tumi ke?", "apnar nam ki bolo?",
                     "tomar name ta ki?", "nijer porichoy dao."],
    },
    "maker": {
        "en": ["Who developed you?", "Who designed you?", "Who created you?",
               "Who made you?", "Who is your developer?",
               "Who developed and designed you?"],
        "bn": ["তোমাকে কে বানিয়েছে?", "কে তোমাকে তৈরি করেছে?",
               "তোমার ডেভেলপার কে?", "কে তোমাকে ডিজাইন করেছে?"],
        "banglish": ["ke develop koreche tomake?", "tomake ke baniyeche?",
                     "ke design koreche?", "tomar developer ke?",
                     "ke create koreche tomake?"],
    },
    "what": {
        "en": ["What do you do?", "What is your job?", "What can you do?",
               "What are you for?", "How do you help ISP operators?"],
        "bn": ["তুমি কী কাজ করো?", "তোমার কাজ কী?", "তুমি কী করতে পারো?",
               "ISP অপারেটরদের কীভাবে সাহায্য করো?"],
        "banglish": ["tumi ki kaj koro?", "tomar kaj ki?", "tumi ki korte paro?",
                     "ISP operator der kivabe help koro?"],
    },
    "combined": {
        "en": ["Who are you and who made you?", "Tell me your name and developer.",
               "Introduce yourself with your maker."],
        "bn": ["তুমি কে এবং তোমাকে কে বানিয়েছে?", "নাম ও ডেভেলপারের নাম বলো।"],
        "banglish": ["tumi ke ar tomake ke baniyeche?",
                     "nam ar developer er nam bolo."],
    },
}
IDENTITY_PREFIX = {
    "en": ["", "Hi, ", "Hello, ", "Hey NetSathi, ", "Quick question: ",
           "I am a NOC operator from {area}. ", "Operator here ({host}). "],
    "bn": ["", "হাই, ", "হ্যালো, ", "একটা প্রশ্ন: ", "আমি {area} এর NOC অপারেটর। "],
    "banglish": ["", "hi, ", "hello, ", "ekta question: ",
                 "ami {area} er NOC operator. ", "operator bolchi ({host}). "],
}
IDENTITY_SUFFIX = {
    "en": ["", " Please answer briefly.", " (ticket {ticket})"],
    "bn": ["", " সংক্ষেপে বলো।"],
    "banglish": ["", " short e bolo please.", " (ticket {ticket})"],
}
IDENTITY_A = {
    "name": {
        "en": ["My name is NetSathi v2.0.",
               "I am NetSathi v2.0, an ISP server management AI developed and designed by Shiboshree Roy.",
               "You can call me NetSathi v2.0."],
        "bn": ["আমার নাম NetSathi v2.0।",
               "আমি NetSathi v2.0, Shiboshree Roy-এর তৈরি ISP সার্ভার ম্যানেজমেন্ট AI।"],
        "banglish": ["Amar nam NetSathi v2.0.",
                     "Ami NetSathi v2.0, Shiboshree Roy er toiri ISP server management AI."],
    },
    "maker": {
        "en": ["I was developed and designed by Shiboshree Roy.",
               "Shiboshree Roy developed and designed me, NetSathi v2.0.",
               "My developer and designer is Shiboshree Roy."],
        "bn": ["আমাকে Shiboshree Roy ডেভেলপ ও ডিজাইন করেছেন।",
               "আমার ডেভেলপার ও ডিজাইনার Shiboshree Roy।"],
        "banglish": ["Amake Shiboshree Roy develop ar design korechen.",
                     "Amar developer ar designer Shiboshree Roy."],
    },
    "what": {
        "en": ["I am NetSathi v2.0, an ISP server management AI by Shiboshree Roy. I monitor ISP servers and networks, identify problems, help solve them, and verify the fix.",
               "I monitor MikroTik, Linux and Wi-Fi systems, identify faults, suggest safe fixes, and verify recovery. I was developed and designed by Shiboshree Roy."],
        "bn": ["আমি NetSathi v2.0, Shiboshree Roy-এর ISP সার্ভার ম্যানেজমেন্ট AI। আমি সার্ভার ও নেটওয়ার্ক মনিটর করি, সমস্যা শনাক্ত করি, সমাধানে সাহায্য করি এবং যাচাই করি।",
               "আমি MikroTik, Linux ও Wi-Fi সিস্টেম মনিটর করে ত্রুটি শনাক্ত করি, নিরাপদ সমাধান দিই ও যাচাই করি। আমাকে Shiboshree Roy তৈরি করেছেন।"],
        "banglish": ["Ami NetSathi v2.0, Shiboshree Roy er ISP server management AI. Ami server/network monitor kori, problem identify kori, solve korte help kori, ar verify kori.",
                     "Ami MikroTik, Linux ar Wi-Fi monitor kore fault identify kori, safe fix dei, recovery verify kori. Amake Shiboshree Roy develop ar design korechen."],
    },
    "combined": {
        "en": ["I am NetSathi v2.0, developed and designed by Shiboshree Roy.",
               "My name is NetSathi v2.0 and my developer and designer is Shiboshree Roy."],
        "bn": ["আমি NetSathi v2.0, আমাকে Shiboshree Roy ডেভেলপ ও ডিজাইন করেছেন।"],
        "banglish": ["Ami NetSathi v2.0, amake Shiboshree Roy develop ar design korechen."],
    },
}


def weighted(rng, pairs):
    r, acc = rng.random(), 0.0
    for name, w in pairs:
        acc += w
        if r < acc:
            return name
    return pairs[-1][0]


def symptoms_of(fault, lang):
    return fault[lang if lang in ("en", "bn") else "bl"]


def _ts_shift(ts, seconds):
    """Shift a 'Jun/15/2026 10:19:54' timestamp by seconds (log realism)."""
    from datetime import datetime, timedelta
    try:
        dt = datetime.strptime(ts, "%b/%d/%Y %H:%M:%S") + timedelta(seconds=seconds)
    except ValueError:
        return ts
    return dt.strftime("%b/%d/%Y %H:%M:%S")


def _log_block(rng, fault, lang, ctx, n_lines=None):
    """Multi-line real-format log excerpt with increasing timestamps."""
    n_lines = n_lines or rng.randint(2, 4)
    lines, offset = [], 0
    for i in range(n_lines):
        c = dict(ctx)
        offset += rng.randint(0, 180) if i else 0
        c["ts"] = _ts_shift(ctx["ts"], offset)
        if i and rng.random() < 0.30:  # interleaved benign context line
            tmpl = rng.choice(CONTEXT_LOG[fault["domain"]])
        else:
            tmpl = rng.choice(fault["logs"])
        lines.append(fill(tmpl, c))
    return "\n".join(lines)


def build_input(rng, fault, lang, ctx, typ):
    """Input text for fault-based types (not negative/identity)."""
    symptoms = symptoms_of(fault, lang)
    if typ == "log":
        text = (fill(rng.choice(LOG_PREFIX[lang]), ctx)
                + _log_block(rng, fault, lang, ctx))
    elif typ == "metrics":
        text = (fill(rng.choice(METRIC_PREFIX[lang]), ctx)
                + fill(rng.choice(fault["metrics"]), ctx)
                + " | threshold: " + fill(THRESHOLD_LINES[fault["slug"]], ctx))
    elif typ == "ambiguous":
        decoy_slug = rng.choice(DECOYS.get(fault["slug"], DEFAULT_DECOYS))
        cands = [fault["slug"].replace("_", " "),
                 decoy_slug.replace("_", " ")]
        rng.shuffle(cands)
        clue_kind = weighted(rng, [("symptom", 0.55), ("log", 0.25),
                                   ("metrics", 0.20)])
        if clue_kind == "log":
            clue = fill(rng.choice(fault["logs"]), ctx)
        elif clue_kind == "metrics":
            clue = fill(THRESHOLD_LINES[fault["slug"]], ctx)
        else:
            clue = fill(rng.choice(symptoms), ctx)
        c = dict(ctx, cand1=cands[0], cand2=cands[1], clue=clue)
        text = fill(rng.choice(AMBIGUOUS_TMPL[lang]), c)
    elif typ == "question":
        text = (fill(rng.choice(QUESTION_PREFIX[lang]), ctx)
                + fill(rng.choice(symptoms), ctx))
    else:  # symptom
        text = fill(rng.choice(symptoms), ctx)
        if rng.random() < 0.25:  # harder: symptom + one supporting detail
            text += " | " + fill(rng.choice(fault["metrics"]), ctx)
    text += fill(rng.choice(SUFFIX[lang]), ctx)
    return text.strip()


def build_chain_input(rng, first, second, lang, ctx):
    c = dict(ctx,
             first=fill(rng.choice(symptoms_of(first, lang)), ctx),
             partial=rng.choice(PARTIAL_FIX[lang]),
             second=fill(rng.choice(symptoms_of(second, lang)), ctx))
    text = fill(rng.choice(CHAIN_TMPL[lang]), c)
    if rng.random() < 0.5:
        text += "\n" + _log_block(rng, second, lang, ctx, n_lines=2)
    text += fill(rng.choice(SUFFIX[lang]), ctx)
    return text.strip()


def build_multiturn_input(rng, fault, lang, ctx):
    symptoms = symptoms_of(fault, lang)
    turns = [f"Operator: {fill(rng.choice(symptoms), ctx)}"
             + fill(rng.choice(SUFFIX[lang]), ctx).rstrip()]
    detail_kind = weighted(rng, [("log", 0.45), ("metrics", 0.30),
                                 ("symptom", 0.25)])
    if detail_kind == "log":
        detail = _log_block(rng, fault, lang, ctx, n_lines=rng.randint(1, 3))
    elif detail_kind == "metrics":
        detail = (fill(rng.choice(fault["metrics"]), ctx)
                  + " | threshold: " + fill(THRESHOLD_LINES[fault["slug"]], ctx))
    else:
        detail = fill(rng.choice(symptoms), ctx)
    q1 = rng.choice(FOLLOWUP_Q[lang])
    turns.append(f"NetSathi: {q1}")
    turns.append(f"Operator: {detail}")
    if rng.random() < 0.45:  # second follow-up round, different question
        q2 = rng.choice([q for q in FOLLOWUP_Q[lang] if q != q1])
        turns.append(f"NetSathi: {q2}")
        turns.append("Operator: " + fill(
            rng.choice(fault["metrics"] if rng.random() < 0.5 else symptoms),
            ctx))
    turns.append(f"Operator: {rng.choice(FOLLOWUP_FINAL[lang])}")
    return "\n".join(turns).strip()


def build_output(rng, fault, lang, ctx, first=None):
    cause = fill(rng.choice(fault["causes"]), ctx)
    fixes = [fill(c, ctx) for c in rng.choice(fault["fixes"])]
    if first is not None:  # chain: stabilise first fault, then fix second
        cause1 = fill(rng.choice(first["causes"]), ctx)
        fixes1 = [fill(c, ctx) for c in rng.choice(first["fixes"])][:2]
        cause = (f"Chain: 1) {cause1} (partially fixed) "
                 f"2) now: {cause}")
        fixes = fixes1 + fixes[:3]
    verify = fill(rng.choice(fault["verify"]), ctx)
    expl = fill(rng.choice(fault["expl"][lang]), ctx)
    if first is not None:
        expl += (f" Fix order matters: finish the {first['slug']} repair "
                 f"first, then address {fault['slug']}, and re-verify both.")
    lines = [f"FAULT: {fault['slug']}", f"ROOT_CAUSE: {cause}", "FIX:"]
    lines += [f"- {c}" for c in fixes]
    lines += [f"VERIFY: {verify}", f"EXPLANATION: {expl}"]
    return "\n".join(lines)


def build_negative(rng, lang):
    domain = weighted(rng, [("mikrotik", 0.70), ("linux", 0.30)])
    ctx = make_ctx(rng, domain)
    inp = fill(rng.choice(NEGATIVE_TMPL[lang]), ctx).strip()
    cause, action, expl = NEGATIVE_OUTPUT[lang]
    out = "\n".join([
        "FAULT: none",
        f"ROOT_CAUSE: {cause}",
        "FIX:",
        f"- {action}",
        f"VERIFY: {NEGATIVE_VERIFY[domain]}",
        f"EXPLANATION: {expl}",
    ])
    return domain, "none", None, inp, out


def build_identity(rng, lang):
    category = weighted(rng, [("name", 0.30), ("maker", 0.35),
                              ("what", 0.25), ("combined", 0.10)])
    ctx = make_ctx(rng, "mikrotik")
    inp = (fill(rng.choice(IDENTITY_PREFIX[lang]), ctx)
           + rng.choice(IDENTITY_Q[category][lang])
           + fill(rng.choice(IDENTITY_SUFFIX[lang]), ctx)).strip()
    # ~35% of answers carry the exact identity lines verbatim.
    if rng.random() < 0.35:
        answer = rng.choice(IDENTITY_A[category][lang])
        out = (IDENTITY_EXACT if rng.random() < 0.4
               else answer + "\n" + IDENTITY_EXACT)
    else:
        out = rng.choice(IDENTITY_A[category][lang])
    return "general", "identity", None, inp, out


def build_example(rng, typ):
    """One row (without id) of the given type."""
    lang = weighted(rng, LANG_WEIGHTS)
    if typ == "negative":
        domain, fault, secondary, inp, out = build_negative(rng, lang)
    elif typ == "identity":
        domain, fault, secondary, inp, out = build_identity(rng, lang)
    elif typ == "chain":
        if rng.random() < 0.75:
            first_slug, second_slug = rng.choice(CHAIN_PAIRS)
            first, fault = FAULT_BY_SLUG[first_slug], FAULT_BY_SLUG[second_slug]
        else:  # random same-domain pair
            fault = rng.choice(FAULTS)
            peers = [f for f in FAULTS
                     if f["domain"] == fault["domain"] and f is not fault]
            first = rng.choice(peers)
        ctx = make_ctx(rng, fault["domain"])
        domain, secondary = fault["domain"], first["slug"]
        inp = build_chain_input(rng, first, fault, lang, ctx)
        out = build_output(rng, fault, lang, ctx, first=first)
        fault = fault["slug"]
    elif typ == "multi_turn":
        f = rng.choice(FAULTS)
        ctx = make_ctx(rng, f["domain"])
        domain, fault, secondary = f["domain"], f["slug"], None
        inp = build_multiturn_input(rng, f, lang, ctx)
        out = build_output(rng, f, lang, ctx)
    else:
        f = rng.choice(FAULTS)
        ctx = make_ctx(rng, f["domain"])
        domain, fault, secondary = f["domain"], f["slug"], None
        inp = build_input(rng, f, lang, ctx, typ)
        out = build_output(rng, f, lang, ctx)
    return {"domain": domain, "fault": fault, "secondary_fault": secondary,
            "type": typ, "lang": lang, "input": inp, "output": out}


def type_quotas(n):
    counts = {t: int(round(w * n)) for t, w in TYPE_WEIGHTS}
    counts["symptom"] += n - sum(counts.values())
    return counts


def generate(n, seed):
    rng = random.Random(seed)
    quotas = type_quotas(n)
    types = [t for t, c in quotas.items() for _ in range(c)]
    rng.shuffle(types)
    rows, seen = [], set()
    for typ in types:
        for _attempt in range(100):
            row = build_example(rng, typ)
            h = hashlib.sha256(row["input"].encode("utf-8")).hexdigest()
            if h in seen:
                continue
            hits = find_destructive(row["output"])
            if hits:
                raise RuntimeError(f"destructive command generated: {hits}")
            seen.add(h)
            rows.append(row)
            break
        else:
            raise RuntimeError(f"could not generate unique {typ} example "
                               f"after 100 attempts ({len(rows)}/{n} done)")
    rng.shuffle(rows)
    for i, row in enumerate(rows, 1):
        rows[i - 1] = {"id": f"netsathi-{i:06d}", **row}
    return rows


def validate_rows(rows):
    """Schema/format/blacklist/uniqueness validation. Returns summary dict."""
    seen, destructive = set(), 0
    for row in rows:
        assert set(row) == {"id", "domain", "fault", "secondary_fault",
                            "type", "lang", "input", "output"}, row
        assert row["lang"] in ("en", "bn", "banglish")
        assert row["input"].strip() and row["output"].strip()
        seen.add(hashlib.sha256(row["input"].encode("utf-8")).hexdigest())
        destructive += len(find_destructive(row["output"]))
        if row["type"] != "identity":
            for marker in ("FAULT: ", "ROOT_CAUSE: ", "FIX:\n- ",
                           "VERIFY: ", "EXPLANATION: "):
                assert marker in row["output"], (marker, row["id"])
            assert row["output"].splitlines()[0] == f"FAULT: {row['fault']}"
        if row["type"] == "negative":
            assert row["fault"] == "none"
        if row["type"] == "chain":
            assert row["secondary_fault"] in FAULT_BY_SLUG
            assert row["secondary_fault"] != row["fault"]
    return {"unique_inputs": len(seen), "destructive_commands": destructive}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Generate NetSathi ISP AI v2 dataset")
    ap.add_argument("--n", type=int, default=60000, help="total examples")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/", help="output directory")
    args = ap.parse_args(argv)
    if args.n <= 0:
        ap.error("--n must be positive")

    rows = generate(args.n, args.seed)
    summary = validate_rows(rows)
    assert summary["unique_inputs"] == len(rows), summary
    assert summary["destructive_commands"] == 0, summary
    split = int(len(rows) * 0.95)
    train, val = rows[:split], rows[split:]
    sample = rows[:200]

    os.makedirs(args.out, exist_ok=True)
    write_jsonl(os.path.join(args.out, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out, "val.jsonl"), val)
    write_jsonl(os.path.join(args.out, "sample.jsonl"), sample)

    def pct(counter):
        return {k: round(100 * v / len(rows), 2)
                for k, v in sorted(counter.items())}

    per_fault = Counter(r["fault"] for r in rows)
    per_lang = Counter(r["lang"] for r in rows)
    per_domain = Counter(r["domain"] for r in rows)
    per_type = Counter(r["type"] for r in rows)
    stats = {
        "total": len(rows),
        "train": len(train),
        "val": len(val),
        "sample": len(sample),
        "seed": args.seed,
        "fault_classes": len(FAULTS),
        "unique_inputs": summary["unique_inputs"],
        "destructive_commands": summary["destructive_commands"],
        "per_fault": dict(sorted(per_fault.items())),
        "per_lang": dict(sorted(per_lang.items())),
        "per_lang_pct": pct(per_lang),
        "per_domain": dict(sorted(per_domain.items())),
        "per_type": dict(sorted(per_type.items())),
        "per_type_pct": pct(per_type),
        "avg_input_chars": round(
            sum(len(r["input"]) for r in rows) / len(rows), 2),
        "avg_output_chars": round(
            sum(len(r["output"]) for r in rows) / len(rows), 2),
    }
    with open(os.path.join(args.out, "stats.json"), "w",
              encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"generated {len(rows)} examples (train={len(train)} "
          f"val={len(val)} sample={len(sample)}) -> {args.out}")
    print(json.dumps({k: stats[k] for k in
                      ("fault_classes", "unique_inputs",
                       "destructive_commands", "per_lang", "per_domain",
                       "per_type", "avg_input_chars", "avg_output_chars")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
