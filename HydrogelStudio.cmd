@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m studio.interface
if errorlevel 1 pause
