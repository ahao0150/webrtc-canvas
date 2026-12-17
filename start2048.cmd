@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo See experiments\webrtc-canvas-mvp\README.zh-CN.md
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "experiments\webrtc-canvas-mvp\play2048.py" %*
if errorlevel 1 pause
