@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0검토화면_실행.ps1" %*
set "vt_root_launch_exit=%ERRORLEVEL%"
if not "%vt_root_launch_exit%"=="0" pause
exit /b %vt_root_launch_exit%
