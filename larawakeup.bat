@echo off
echo Lara says hi
set "PATH=D:\anaconda3;D:\anaconda3\Scripts;%PATH%"
set "PYTHONWARNINGS=ignore"
set "PYTHONUNBUFFERED=1"
cd /d "%~dp0"
D:\anaconda3\python.exe -m lara --console %*
pause
