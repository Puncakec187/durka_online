@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Trefa - VSPhone
where py.exe >nul 2>nul
if errorlevel 1 goto python
py -3 -X utf8 -B app.py --vsphone --port 0
goto finish
:python
python -X utf8 -B app.py --vsphone --port 0
:finish
if errorlevel 1 pause
endlocal
