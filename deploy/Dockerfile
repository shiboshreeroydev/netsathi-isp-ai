# NetSathi v2.0 — Develop and design: Shiboshree Roy
# Agent + dashboard image. Slim on purpose: flask + gunicorn only.
# The PyTorch bundle / GGUF model are NOT baked in (multi-GB, and the
# from-scratch checkpoint changes often) — mount them read-only and set
# NETSATHI_CHECKPOINT / NETSATHI_GGUF_PATH; without them the agent honestly
# runs on the rules backend. See docker-compose.yml.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NETSATHI_DASHBOARD_HOST=0.0.0.0 \
    NETSATHI_DASHBOARD_PORT=8787 \
    NETSATHI_STORE_PATH=/data/incidents.db \
    NETSATHI_AUDIT_PATH=/data/audit.jsonl \
    NETSATHI_LOG_FORMAT=json

# iputils-ping: the ping monitor shells out to it (ICMP-socket fallback
# exists, but the binary is the reliable path in a container).
RUN apt-get update \
 && apt-get install -y --no-install-recommends iputils-ping \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "flask>=3.0,<4" "gunicorn>=22,<24" \
 && useradd --uid 10001 --create-home netsathi \
 && mkdir -p /data && chown netsathi:netsathi /data

WORKDIR /app
COPY agent/ agent/
COPY dashboard/ dashboard/
COPY deploy/ deploy/

USER netsathi
VOLUME ["/data"]
EXPOSE 8787

# /health is public by design (liveness only, no data).
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=4)"

# 1 worker: mode/session state is in-process. Set NETSATHI_SECRET_KEY and
# NETSATHI_DASHBOARD_PASSWORD in the environment — the dashboard REFUSES a
# non-localhost bind without a password, so the container will not start
# unauthenticated. Agent service overrides this CMD (see compose).
CMD ["gunicorn", "--workers", "1", "--threads", "4", \
     "--bind", "0.0.0.0:8787", "--timeout", "120", "dashboard.app:app"]
