@echo off
setlocal
cd /d "%~dp0" || exit /b 1
py -3.13 -B -X utf8 -m full_gallery --evaluate
set "status=%errorlevel%"
pause
exit /b %status%
