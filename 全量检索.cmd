@echo off
setlocal
cd /d "%~dp0" || exit /b 1
py -3.13 -B -X utf8 -m full_gallery --interactive
set "status=%errorlevel%"
if not "%status%"=="0" pause
exit /b %status%
