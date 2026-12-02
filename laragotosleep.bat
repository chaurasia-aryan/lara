@echo off
echo Putting Lara to sleep...
D:\anaconda3\python.exe -c "import psutil, os; [p.kill() for p in psutil.process_iter(['cmdline']) if p.info['cmdline'] and any('lara' in arg for arg in p.info['cmdline']) and p.pid != os.getpid()]" >nul 2>&1
taskkill /F /IM QtWebEngineProcess.exe >nul 2>&1
echo Done. Lara is asleep.
