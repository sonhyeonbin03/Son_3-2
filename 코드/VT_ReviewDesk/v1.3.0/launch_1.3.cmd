@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_1.3.ps1" %*
set "vt_launch_exit=%ERRORLEVEL%"
if not "%vt_launch_exit%"=="0" pause
exit /b %vt_launch_exit%
