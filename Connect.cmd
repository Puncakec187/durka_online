@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Trefa - Connect
where py.exe >nul 2>nul
if errorlevel 1 goto python
py -3 -X utf8 -B app.py --connect
goto finish
:python
python -X utf8 -B app.py --connect
:finish
if errorlevel 1 pause
endlocal
