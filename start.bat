@echo off
setlocal
cd /d "%~dp0"
where pyw >nul 2>&1
if not errorlevel 1 (
  start "" pyw -3 -m gguf_run --gui %*
  exit /b 0
)
where pythonw >nul 2>&1
if not errorlevel 1 (
  start "" pythonw -m gguf_run --gui %*
  exit /b 0
)
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -m gguf_run --gui %*
  exit /b %ERRORLEVEL%
)
where python >nul 2>&1
if errorlevel 1 (
  echo Python 3.9+ is required. Install from https://www.python.org/downloads/
  pause
  exit /b 1
)
python -m gguf_run --gui %*
exit /b %ERRORLEVEL%
