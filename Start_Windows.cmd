@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".cache\face_landmarker.task" goto setup
if exist ".venv\lip-ready" goto ready
:setup
where uv >nul 2>&1
if errorlevel 1 (
  echo Install uv in PowerShell, then reopen this file.
  echo winget install --id astral-sh.uv -e
  goto fail
)
echo Preparing Python 3.12 and LipCommand. Internet required for first setup.
uv sync --frozen || goto fail
".venv\Scripts\python.exe" prefetch.py || goto fail
echo ready>".venv\lip-ready"
:ready
cd starter || goto fail
if /i "%~1"=="test" goto tests
echo Wait for Application startup complete, then open http://127.0.0.1:8000
echo Press Ctrl+C to stop.
"..\.venv\Scripts\python.exe" -m uvicorn lipcmd.api:create_app --factory --host 127.0.0.1 --port 8000
if errorlevel 1 goto fail
exit /b 0
:tests
"..\.venv\Scripts\python.exe" -m pytest tests -ra
exit /b %errorlevel%
:fail
echo Setup or startup failed. Check the message above.
if /i not "%~1"=="test" pause
exit /b 1
