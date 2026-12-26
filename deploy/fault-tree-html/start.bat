@echo off
setlocal
if not "%~1"=="" (
    "%~1" "%~dp0start.py"
    exit /b
)
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 "%~dp0start.py"
    exit /b
)
python "%~dp0start.py"
