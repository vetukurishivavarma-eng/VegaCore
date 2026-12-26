@echo off
cd /d "%~dp0.."
where py >nul 2>nul || (echo Install official Python 3.10+ first. & pause & exit /b 1)
echo Launching local dashboard at http://127.0.0.1:8765
start "" "http://127.0.0.1:8765"
py -3 dashboard\server.py
pause
