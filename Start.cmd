@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Trefa - Start
where py.exe >nul 2>nul
if errorlevel 1 goto python
py -3 -X utf8 -B app.py --offline
goto finish
:python
python -X utf8 -B app.py --offline
:finish
if errorlevel 1 pause
endlocal
