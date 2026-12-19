"""NetSathi v2.0 ISP AI dashboard (Flask, no external assets).

NetSathi v2.0 — Develop and design: Shiboshree Roy

Run standalone:  python dashboard/app.py        -> http://127.0.0.1:8787
Or from root:    python -m dashboard.app
Production:      gunicorn --workers 1 --threads 4 dashboard.app:app
                 (see deploy/; 1 worker because mode/session state is
                 in-process — set NETSATHI_SECRET_KEY so sessions survive
                 restarts)

Auth policy (v2):
- NETSATHI_DASHBOARD_PASSWORD set  -> login required for everything except
  GET /health (liveness). Session cookie (HttpOnly, SameSite=Lax),
  constant-time password compare, per-IP login rate limit, CSRF token on
  state-changing POSTs, /logout.
- Password unset + localhost bind  -> dev mode: no login, loud warning in
  logs, UI banner and /health (auth_mode="dev-localhost").
- Password unset + non-localhost bind (0.0.0.0, LAN IP, ...) -> REFUSED:
  create_app raises RuntimeError. An unauthenticated control panel that can
  switch the agent to auto mode must never be network-exposed.

/health  JSON: status, version, uptime_s, mode, db_ok, backend, auth_mode.
         Public (for Docker/systemd/Prometheus liveness); reveals no data.
/metrics Prometheus text: incidents by status, checks total/failed,
         fixes by mode, audit actions by mode/status, uptime. Requires
         login when a password is set (scrape via a session cookie or run
         the exporter on localhost in dev mode).

Env: NETSATHI_DASHBOARD_PASSWORD / NETSATHI_SECRET_KEY /
NETSATHI_DASHBOARD_HOST / NETSATHI_DASHBOARD_PORT (or PORT) /
NETSATHI_DB / NETSATHI_AUDIT / NETSATHI_MODE / NETSATHI_CONFIG /
NETSATHI_CHECKPOINT / NETSATHI_GGUF_PATH / NETSATHI_INFERENCE_BACKEND /
NETSATHI_COOKIE_SECURE=1 (behind HTTPS).
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import wraps

_DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_DASHBOARD_DIR)
for _path in (_PROJECT_ROOT, _DASHBOARD_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from flask import (Flask, jsonify, redirect, request, session,  # noqa: E402
                   url_for)

from agent import __version__  # noqa: E402
from agent.config import ConfigError, load_config, validate_config  # noqa: E402
from agent.diagnosis import diagnose  # noqa: E402
from agent.inference import get_engine  # noqa: E402
from agent.loop import IDENTITY, AgentLoop  # noqa: E402
from agent.monitors import system_metrics  # noqa: E402
from agent.playbook import MODES  # noqa: E402
from agent.store import LIFECYCLE, IncidentStore  # noqa: E402

log = logging.getLogger("netsathi.dashboard")
DEFAULT_DB = os.path.join(_PROJECT_ROOT, "agent", "incidents.db")
DEFAULT_AUDIT = os.path.join(_PROJECT_ROOT, "agent", "audit.jsonl")
_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", ""}

LOGIN_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NetSathi v2.0 — Login</title>
<style>body{margin:0;background:#0b1220;color:#e6edf7;
font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
display:flex;min-height:100vh;align-items:center;justify-content:center}
.card{background:#111a2e;border:1px solid #22345c;border-radius:12px;
padding:28px;width:min(360px,90vw)}h1{font-size:20px;margin:0 0 4px}
h1 span{color:#2dd4bf}.sub{color:#93a5c4;font-size:13px;margin-bottom:18px}
label{font-size:13px;color:#93a5c4}input{width:100%;box-sizing:border-box;
margin:6px 0 14px;padding:10px;border-radius:8px;border:1px solid #22345c;
background:#16223c;color:#e6edf7}button{width:100%;padding:10px;border:0;
border-radius:8px;background:#38bdf8;color:#06283d;font-weight:700;
cursor:pointer}.err{color:#f87171;font-size:13px;margin-bottom:12px}
footer{color:#93a5c4;font-size:12px;text-align:center;margin-top:18px}
</style></head><body><div class="card">
<h1>Net<span>Sathi</span> ISP AI</h1>
<div class="sub">Operator login · v2.0</div>
__ERROR__
<form method="post" action="/login">
<input type="hidden" name="csrf_token" value="__CSRF__">
<label for="password">Dashboard password</label>
<input id="password" name="password" type="password" autocomplete="current-password" autofocus>
<button type="submit">Login</button></form>
<footer>NetSathi v2.0 — Develop and design: Shiboshree Roy</footer>
</div></body></html>"""


INDEX_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NetSathi v2.0 ISP AI — Qodora</title>
<meta name="csrf-token" content="__CSRF__">
<style>
:root{--bg:#0b1220;--panel:#111a2e;--panel2:#16223c;--line:#22345c;
--text:#e6edf7;--muted:#93a5c4;--accent:#2dd4bf;--accent2:#38bdf8;
--warn:#fbbf24;--bad:#f87171;--ok:#34d399}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;justify-content:space-between;align-items:center;
padding:16px 24px;border-bottom:1px solid var(--line);
background:linear-gradient(90deg,#0e1830,#0b1220)}
.brand{font-size:22px;font-weight:700}.brand span{color:var(--accent)}
.sub{color:var(--muted);font-size:13px}
main{padding:20px 24px;max-width:1280px;margin:0 auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
gap:14px;margin-bottom:18px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
padding:16px}.card .label{color:var(--muted);font-size:12px;
text-transform:uppercase;letter-spacing:.08em}
.card .value{font-size:28px;font-weight:700;margin-top:6px}
.card .hint{color:var(--muted);font-size:12px;margin-top:4px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;
padding:18px;margin-bottom:18px}
.panel h2{margin:0 0 12px;font-size:16px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px;border-bottom:1px solid var(--line);
vertical-align:top}th{color:var(--muted);font-weight:600}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;
border:1px solid var(--line);background:var(--panel2)}
.badge.open{color:var(--warn)}.badge.closed{color:var(--ok)}
button{background:var(--panel2);color:var(--text);border:1px solid var(--line);
border-radius:8px;padding:8px 14px;cursor:pointer;font-size:13px}
button:hover{border-color:var(--accent)}
button.active{background:var(--accent);color:#04241f;font-weight:700}
button.primary{background:var(--accent2);color:#06283d;font-weight:700}
textarea{width:100%;min-height:76px;background:var(--panel2);color:var(--text);
border:1px solid var(--line);border-radius:8px;padding:10px;font-size:14px}
pre{background:#0a0f1c;border:1px solid var(--line);border-radius:8px;
padding:12px;overflow:auto;font-size:12.5px;white-space:pre-wrap}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.muted{color:var(--muted);font-size:13px}
footer{color:var(--muted);font-size:12px;padding:0 24px 24px;text-align:center}
</style></head><body>
<header><div><div class="brand">Net<span>Sathi</span> ISP AI</div>
<div class="sub">Autonomous fault diagnosis &amp; safe remediation · v2.0</div></div>
<div class="sub">Powered by <b>Qodora</b> Software Solution Service Ltd. <form method="post" action="/logout" style="display:inline"><input type="hidden" name="csrf_token" value="__CSRF__"><button type="submit" id="logoutBtn">Logout</button></form></div>
</header>
<main>
<div id="devWarn" class="panel" style="display:none;border-color:var(--warn)"><b>Localhost dev mode:</b> no dashboard password is set (NETSATHI_DASHBOARD_PASSWORD). Anyone who can reach this port has full control. Set a password before exposing it beyond 127.0.0.1 — remote bind without a password is refused.</div>
<section class="cards" id="cards"></section>
<section class="panel"><h2>Safety mode</h2>
<div class="row" id="modeRow">
<button data-mode="dry-run">Dry-run (executes nothing)</button>
<button data-mode="approval">Approval</button>
<button data-mode="auto">Auto</button>
<button class="primary" id="runOnce">Run checks once</button>
<span class="muted" id="runMsg"></span></div></section>
<section class="panel"><h2>Diagnose a fault</h2>
<textarea id="diagText" placeholder="e.g. PPPoE login hocche na, error 691 / hotspot login page ashe na / nginx down 502"></textarea>
<div class="row" style="margin-top:10px">
<button class="primary" id="diagBtn">Diagnose</button>
<span class="muted">Source is labelled honestly: model vs rules-fallback.</span>
</div><pre id="diagOut" style="display:none"></pre></section>
<section class="panel"><h2>Incidents</h2>
<table><thead><tr><th>ID</th><th>Time (UTC)</th><th>Fault</th><th>Source</th>
<th>Status</th><th>Detail</th></tr></thead><tbody id="incidents"></tbody></table>
</section>
<section class="panel"><h2>Audit log (latest)</h2><pre id="audit">—</pre></section>
<section class="panel"><h2>About</h2>
<p class="muted"><b>NetSathi v2.0 — Develop and design: Shiboshree Roy</b><br>
ISP fault diagnosis &amp; safe remediation by Qodora Software Solution
Service Ltd., Banani, Dhaka. Inference backend is labelled honestly
(GGUF / PyTorch bundle / rules-fallback) — the dashboard never claims a
model answered when the rule engine did. Default mode is dry-run: no
command runs without approval/auto.</p></section>
</main>
<footer>NetSathi v2.0 — Develop and design: Shiboshree Roy ·
Qodora Software Solution Service Ltd., Banani, Dhaka</footer>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",
">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function getJSON(u){const r=await fetch(u);return r.json()}
const CSRF=document.querySelector('meta[name="csrf-token"]').content;
async function postJSON(u,body){const r=await fetch(u,{method:"POST",
headers:{"Content-Type":"application/json","X-CSRF-Token":CSRF},
body:JSON.stringify(body||{})});
if(r.status===401){location.href="/login";throw new Error("login required")}
return r.json()}
async function refresh(){
 const s=await getJSON("/api/status");const m=s.metrics||{};const c=s.incidents||{};
 $("devWarn").style.display=s.auth_mode==="dev-localhost"?"block":"none";
 const be=s.backend||{};
 const cards=[["Mode",s.mode,"safety gate for playbook execution"],
 ["Backend",be.backend||"rules",be.backend_detail||""],
 ["Open incidents",c.open??0,(c.total??0)+" total · "+(c.closed??0)+" closed"],
 ["Memory",(m.mem_percent??"—")+"%",(m.mem_used_mb??"—")+" / "+(m.mem_total_mb??"—")+" MB"],
 ["Disk",(m.disk_percent??"—")+"%",(m.disk_free_gb??"—")+" GB free"],
 ["Load 1m",m.load_1m??m.cpu_percent??"—",(m.cpu_count??"—")+" CPUs · "+(m.source||"")]];
 $("cards").innerHTML=cards.map(x=>'<div class="card"><div class="label">'+
  esc(x[0])+'</div><div class="value">'+esc(x[1])+'</div><div class="hint">'+
  esc(x[2])+"</div></div>").join("");
 document.querySelectorAll("#modeRow button[data-mode]").forEach(b=>
  b.classList.toggle("active",b.dataset.mode===s.mode));
 const inc=await getJSON("/api/incidents?limit=25");
 $("incidents").innerHTML=(inc.incidents||[]).map(i=>"<tr><td>"+i.id+
  "</td><td>"+esc((i.ts||"").slice(0,19).replace("T"," "))+"</td><td><code>"+
  esc(i.fault)+"</code></td><td>"+esc(i.source)+'</td><td><span class="badge '+
  (i.status==="closed"?"closed":"open")+'">'+esc(i.status)+"</span></td><td>"+
  esc((i.detail||"").slice(0,160))+"</td></tr>").join("")||
  '<tr><td colspan="6" class="muted">No incidents yet. Run checks once.</td></tr>';
 const a=await getJSON("/api/audit?limit=15");
 $("audit").textContent=(a.entries||[]).map(e=>e.timestamp+"  ["+e.mode+"] "+
  e.fault+"  "+((e.action||{}).command||(e.action||{}).name||"")+"  -> "+
  ((e.result||{}).status||"")).join("\\n")||"No audit entries yet.";
}
document.querySelectorAll("#modeRow button[data-mode]").forEach(b=>
 b.onclick=async()=>{await postJSON("/api/mode",{mode:b.dataset.mode});refresh()});
$("runOnce").onclick=async()=>{$("runMsg").textContent="Running checks…";
 const r=await postJSON("/api/run-once",{});
 $("runMsg").textContent=r.ok?"All targets OK.":
  (r.incidents||[]).length+" incident(s) handled ("+r.mode+").";refresh()};
$("diagBtn").onclick=async()=>{const text=$("diagText").value.trim();
 if(!text)return;const r=await postJSON("/api/diagnose",{text});
 $("diagOut").style.display="block";
 $("diagOut").textContent=JSON.stringify(r,null,2)};
refresh();setInterval(refresh,15000);
</script></body></html>"""

def _is_localhost(host: str) -> bool:
    return (host or "").strip().lower() in _LOCAL_HOSTS


def create_app(config: dict | None = None) -> Flask:
    config = config or {}
    env = os.environ
    host = config.get("host") or config.get("dashboard_host") \
        or env.get("NETSATHI_DASHBOARD_HOST", "127.0.0.1")
    if "password" in config or "dashboard_password" in config:
        # Explicit config (even None) wins over env — tests/embedding.
        password = config.get("password") or config.get("dashboard_password")
    else:
        password = env.get("NETSATHI_DASHBOARD_PASSWORD") or None
    if password is not None and not str(password):
        password = None
    if not password and not _is_localhost(host):
        raise RuntimeError(
            f"refusing to bind dashboard to non-localhost host {host!r} "
            "without a password: set NETSATHI_DASHBOARD_PASSWORD, or bind "
            "127.0.0.1 for localhost dev mode")
    auth_mode = "password" if password else "dev-localhost"
    if auth_mode == "dev-localhost":
        log.warning("dashboard in LOCALHOST DEV MODE: no "
                    "NETSATHI_DASHBOARD_PASSWORD set, login disabled. "
                    "Set a password before exposing beyond 127.0.0.1.")

    app = Flask(__name__)
    secret = config.get("secret_key") or env.get("NETSATHI_SECRET_KEY")
    if not secret:
        secret = secrets.token_hex(32)
        if password:
            log.warning("NETSATHI_SECRET_KEY unset: generated a per-process "
                        "secret; logins will not survive a restart")
    app.secret_key = secret
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=env.get("NETSATHI_COOKIE_SECURE") == "1",
        PERMANENT_SESSION_LIFETIME=12 * 3600,
    )
    state = {
        "mode": config.get("mode") or env.get("NETSATHI_MODE", "dry-run"),
        "host": host,
        "port": int(config.get("port") or config.get("dashboard_port")
                    or env.get("NETSATHI_DASHBOARD_PORT")
                    or env.get("PORT", "8787")),
        "db_path": config.get("db_path") or config.get("store_path")
                   or env.get("NETSATHI_STORE_PATH") or env.get("NETSATHI_DB")
                   or DEFAULT_DB,
        "audit_path": config.get("audit_path")
                      or env.get("NETSATHI_AUDIT_PATH")
                      or env.get("NETSATHI_AUDIT") or DEFAULT_AUDIT,
        "config_path": config.get("config_path")
                       or env.get("NETSATHI_CONFIG"),
        "checkpoint_dir": config.get("checkpoint_dir")
                          or env.get("NETSATHI_CHECKPOINT"),
        "gguf_path": config.get("gguf_path") or env.get("NETSATHI_GGUF_PATH"),
        "inference_backend": config.get("inference_backend")
                             or env.get("NETSATHI_INFERENCE_BACKEND", "auto"),
        "auth_mode": auth_mode,
        "started_at": time.monotonic(),
    }
    if state["mode"] not in MODES:
        state["mode"] = "dry-run"
    app.config["NETSATHI_STATE"] = state
    engine = get_engine(checkpoint_dir=state["checkpoint_dir"],
                        gguf_path=state["gguf_path"],
                        preference=state["inference_backend"])
    login_failures: dict[str, deque] = defaultdict(deque)

    def store() -> IncidentStore:
        return IncidentStore(state["db_path"])

    def uptime_s() -> float:
        return round(time.monotonic() - state["started_at"], 1)

    def csrf_token() -> str:
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    def csrf_ok() -> bool:
        supplied = request.headers.get("X-CSRF-Token") \
            or request.form.get("csrf_token", "")
        expected = session.get("csrf", "")
        return bool(expected) and hmac.compare_digest(
            str(supplied), str(expected))

    def logged_in() -> bool:
        return auth_mode == "dev-localhost" or bool(session.get("authed"))

    def require_auth(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if logged_in():
                return view(*args, **kwargs)
            if request.path.startswith("/api/") or request.path == "/metrics":
                return jsonify({"error": "login required"}), 401
            return redirect(url_for("login", next=request.path))
        return wrapper

    def require_csrf(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if auth_mode == "password" and not csrf_ok():
                return jsonify({"error": "missing/invalid CSRF token"}), 403
            return view(*args, **kwargs)
        return wrapper

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:")
        return resp

    # -- auth ---------------------------------------------------------------
    @app.get("/login")
    def login():
        if logged_in() and auth_mode == "dev-localhost":
            return redirect(url_for("index"))
        if session.get("authed"):
            return redirect(url_for("index"))
        return (LOGIN_HTML.replace("__CSRF__", csrf_token())
                .replace("__ERROR__", "")), 200, \
            {"Content-Type": "text/html; charset=utf-8"}

    @app.post("/login")
    def login_post():
        if auth_mode == "dev-localhost":
            return redirect(url_for("index"))
        if not csrf_ok():
            return "invalid CSRF token", 403
        ip = request.remote_addr or "unknown"
        now = time.monotonic()
        failures = login_failures[ip]
        while failures and now - failures[0] > 300:
            failures.popleft()
        if len(failures) >= 5:
            log.warning("login rate-limited for %s", ip)
            return (LOGIN_HTML.replace("__CSRF__", csrf_token()).replace(
                "__ERROR__",
                '<div class="err">Too many failed attempts. '
                'Try again in a few minutes.</div>')), 429, \
                {"Content-Type": "text/html; charset=utf-8"}
        supplied = request.form.get("password", "")
        if password and hmac.compare_digest(str(supplied), str(password)):
            failures.clear()
            session.clear()
            session["authed"] = True
            session.permanent = True
            csrf_token()  # fresh CSRF token after login
            nxt = request.args.get("next") or "/"
            if not nxt.startswith("/") or nxt.startswith("//"):
                nxt = "/"
            return redirect(nxt)
        failures.append(now)
        log.warning("failed dashboard login from %s", ip)
        return (LOGIN_HTML.replace("__CSRF__", csrf_token()).replace(
            "__ERROR__",
            '<div class="err">Wrong password.</div>')), 401, \
            {"Content-Type": "text/html; charset=utf-8"}

    @app.post("/logout")
    @require_auth
    @require_csrf
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # -- pages / health / metrics -------------------------------------------
    @app.get("/")
    @require_auth
    def index():
        html = INDEX_HTML.replace("__CSRF__", csrf_token())
        return html, 200, {"Content-Type": "text/html; charset=utf-8"}

    @app.get("/health")
    def health():
        db_ok = store().ping()
        return jsonify({
            "status": "ok" if db_ok else "degraded",
            "app": "NetSathi ISP AI",
            "identity": IDENTITY,
            "version": __version__,
            "uptime_s": uptime_s(),
            "mode": state["mode"],
            "db_ok": db_ok,
            "auth_mode": auth_mode,
            "backend": engine.status(),
        }), 200 if db_ok else 503

    @app.get("/metrics")
    @require_auth
    def metrics():
        st = store()
        counts = st.counts_by_status()
        stats = st.get_stats()
        lines = []

        def metric(name, help_text, mtype, samples):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {mtype}")
            lines.extend(samples)

        metric("netsathi_uptime_seconds", "Dashboard uptime in seconds",
               "gauge", [f"netsathi_uptime_seconds {uptime_s()}"])
        metric("netsathi_incidents", "Incidents by status", "gauge",
               [f'netsathi_incidents{{status="{s}"}} {counts.get(s, 0)}'
                for s in LIFECYCLE])
        metric("netsathi_checks_total", "Monitor checks run (agent, persisted)",
               "counter",
               [f"netsathi_checks_total {stats.get('checks_total', 0)}"])
        metric("netsathi_checks_failed_total", "Monitor checks failed",
               "counter",
               ["netsathi_checks_failed_total "
                f"{stats.get('checks_failed', 0)}"])
        metric("netsathi_fixes_total", "Playbook fix runs by safety mode",
               "counter",
               [f'netsathi_fixes_total{{mode="{m}"}} '
                f'{stats.get("fixes_" + m, 0)}' for m in MODES])
        # Audit-derived action counts (works even for direct Executor use).
        audit_counts: dict[tuple, int] = {}
        if os.path.isfile(state["audit_path"]):
            try:
                with open(state["audit_path"], encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            entry = json.loads(line)
                        except ValueError:
                            continue
                        key = (str(entry.get("mode", "unknown")),
                               str((entry.get("result") or {})
                                   .get("status", "unknown")))
                        audit_counts[key] = audit_counts.get(key, 0) + 1
            except OSError:
                pass
        metric("netsathi_audit_actions_total",
               "Audited playbook actions by mode and result status",
               "counter",
               [f'netsathi_audit_actions_total{{mode="{m}",status="{s}"}} {n}'
                for (m, s), n in sorted(audit_counts.items())]
               or ['netsathi_audit_actions_total{mode="dry-run",'
                   'status="none"} 0'])
        metric("netsathi_backend_info",
               "Active inference backend (1 = active)", "gauge",
               [f'netsathi_backend_info{{backend="{engine.backend_name}"}} 1'])
        return "\n".join(lines) + "\n", 200, \
            {"Content-Type": "text/plain; version=0.0.4; charset=utf-8"}

    # -- API ------------------------------------------------------------------
    @app.get("/api/status")
    @require_auth
    def api_status():
        return jsonify({
            "app": "NetSathi ISP AI",
            "identity": IDENTITY,
            "version": __version__,
            "vendor": "Qodora Software Solution Service Ltd.",
            "mode": state["mode"],
            "auth_mode": auth_mode,
            "uptime_s": uptime_s(),
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "metrics": system_metrics(),
            "incidents": store().counts_by_status(),
            "backend": engine.status(),
        })

    @app.get("/api/incidents")
    @require_auth
    def api_incidents():
        try:
            limit = min(int(request.args.get("limit", 100)), 500)
        except ValueError:
            limit = 100
        try:
            incidents = store().list(status=request.args.get("status"),
                                     limit=limit)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"incidents": incidents, "count": len(incidents)})

    @app.get("/api/audit")
    @require_auth
    def api_audit():
        try:
            limit = min(int(request.args.get("limit", 50)), 500)
        except ValueError:
            limit = 50
        entries = []
        if os.path.isfile(state["audit_path"]):
            with open(state["audit_path"], encoding="utf-8") as fh:
                lines = fh.readlines()[-limit:]
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    entries.append({"raw": line})
        return jsonify({"entries": entries, "count": len(entries)})

    @app.post("/api/diagnose")
    @require_auth
    def api_diagnose():
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or "").strip()
        if not text:
            return jsonify({"error": 'POST JSON {"text": "..."} is required'}), 400
        return jsonify(diagnose(text, engine=engine))

    @app.post("/api/mode")
    @require_auth
    @require_csrf
    def api_mode():
        payload = request.get_json(silent=True) or {}
        mode = payload.get("mode")
        if mode not in MODES:
            return jsonify({"error": f"mode must be one of {list(MODES)}"}), 400
        state["mode"] = mode
        log.info("dashboard safety mode changed to %s", mode)
        return jsonify({"mode": state["mode"]})

    @app.post("/api/run-once")
    @require_auth
    @require_csrf
    def api_run_once():
        try:
            cfg = load_config(state["config_path"])
            cfg["mode"] = state["mode"]
            cfg["store_path"] = state["db_path"]
            cfg["audit_path"] = state["audit_path"]
            if state["checkpoint_dir"]:
                cfg["checkpoint_dir"] = state["checkpoint_dir"]
            if state["gguf_path"]:
                cfg["gguf_path"] = state["gguf_path"]
            cfg["inference_backend"] = state["inference_backend"]
            payload = request.get_json(silent=True) or {}
            if isinstance(payload.get("targets"), list):
                cfg["targets"] = payload["targets"]
            cfg = validate_config(cfg)
        except ConfigError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(AgentLoop(cfg).run_once())

    return app


app = create_app()

if __name__ == "__main__":
    _state = app.config["NETSATHI_STATE"]
    print(f"{IDENTITY} | dashboard http://{_state['host']}:{_state['port']} "
          f"auth={_state['auth_mode']} mode={_state['mode']}")
    if _state["auth_mode"] == "dev-localhost":
        print("WARNING: localhost dev mode (no password). Set "
              "NETSATHI_DASHBOARD_PASSWORD before exposing this dashboard.")
    app.run(host=_state["host"], port=_state["port"], threaded=True)
