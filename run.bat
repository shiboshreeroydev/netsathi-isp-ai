@echo off
REM NetSathi v2.0 - Develop and design: Shiboshree Roy
REM Creates a venv, installs dashboard deps, starts dashboard + agent loop.
REM
REM Dashboard password: set NETSATHI_DASHBOARD_PASSWORD before running for
REM a login-protected dashboard, e.g. in this terminal:
REM   set NETSATHI_DASHBOARD_PASSWORD=your-strong-password
REM If it is not set you will be prompted; pressing Enter starts localhost
REM DEV MODE (127.0.0.1 only, no login, warning banner). The dashboard
REM refuses a non-localhost bind without a password.
REM
REM Full model deps (torch etc.) are NOT installed by default - the agent
REM honestly falls back to the rules backend. Set NETSATHI_INSTALL_FULL=1
REM to also install requirements.txt (large download).
setlocal
cd /d %~dp0

if not exist .venv (
  echo [NetSathi] Creating virtual environment...
  py -3 -m venv .venv || python -m venv .venv
)
call .venv\Scripts\activate.bat

echo [NetSathi] Installing dashboard dependencies (flask)...
python -m pip install --upgrade pip
python -m pip install "flask>=3.0,<4"
if "%NETSATHI_INSTALL_FULL%"=="1" (
  echo [NetSathi] NETSATHI_INSTALL_FULL=1 - installing requirements.txt...
  python -m pip install -r requirements.txt
)

if not defined NETSATHI_DASHBOARD_HOST set NETSATHI_DASHBOARD_HOST=127.0.0.1
if not defined NETSATHI_DASHBOARD_PASSWORD (
  echo.
  echo [NetSathi] No NETSATHI_DASHBOARD_PASSWORD set.
  set /p NETSATHI_DASHBOARD_PASSWORD=Type a dashboard password, or press Enter for localhost dev mode:
)
if defined NETSATHI_DASHBOARD_PASSWORD (
  echo [NetSathi] Dashboard login ENABLED.
) else (
  echo [NetSathi] WARNING: localhost dev mode - no login. Do not expose port 8787.
)

set NETSATHI_CONFIG_FILE=agent\config.example.json
if exist agent\config.json set NETSATHI_CONFIG_FILE=agent\config.json
echo [NetSathi] Using config %NETSATHI_CONFIG_FILE% - copy agent\config.example.json to agent\config.json to customise targets.

echo [NetSathi] Starting dashboard on http://%NETSATHI_DASHBOARD_HOST%:8787
start "NetSathi v2.0 Dashboard" cmd /k python dashboard\app.py

echo [NetSathi] Starting agent loop (dry-run by default - see %NETSATHI_CONFIG_FILE%)
echo Press Ctrl+C to stop the agent. Dashboard keeps running in its own window.
python -m agent.loop --config %NETSATHI_CONFIG_FILE%

endlocal
