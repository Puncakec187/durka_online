@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Trefa - Tests
where py.exe >nul 2>nul
if errorlevel 1 goto python
py -3 -X utf8 -B -m unittest discover -s tests -v
if errorlevel 1 goto failed
py -3 -X utf8 -B recognition_replay.py
goto finish
:python
python -X utf8 -B -m unittest discover -s tests -v
if errorlevel 1 goto failed
python -X utf8 -B recognition_replay.py
:finish
if errorlevel 1 goto failed
pause
endlocal
exit /b 0
:failed
pause
endlocal
exit /b 1
