@echo off
setlocal
set "TREFA_VISION=v4"
call "%~dp0Connect.cmd"
exit /b %errorlevel%
