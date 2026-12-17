@echo off
setlocal
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "HF_HOME=%~dp0.runtime"
call "%~dp0start2048.cmd" --vlm %*
