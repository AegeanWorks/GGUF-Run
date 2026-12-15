@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -m gguf_run --interactive %*
  set "ERR=%ERRORLEVEL%"
  goto :done
)
where python >nul 2>&1
if errorlevel 1 (
  echo Python 3.9+ is required. Install from https://www.python.org/downloads/
  pause
  exit /b 1
)
python -m gguf_run --interactive %*
set "ERR=%ERRORLEVEL%"
:done
echo.
pause
exit /b %ERR%
