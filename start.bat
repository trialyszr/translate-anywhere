@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul

if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3 -m venv .venv
    )
    if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" -c "import capture, pystray" >nul 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 goto failed
)

start "" ".venv\Scripts\pythonw.exe" "%~dp0app.py"
if errorlevel 1 goto failed
exit /b 0

:failed
echo 启动失败，请检查 Python 3.10+ 和上方的错误信息。
pause
exit /b 1
