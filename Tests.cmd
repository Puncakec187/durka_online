@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Trefa - Tests
where py.exe >nul 2>nul
if errorlevel 1 goto python
py -3 -X utf8 -B -m unittest discover -s tests -v
goto finish
:python
python -X utf8 -B -m unittest discover -s tests -v
:finish
pause
endlocal
