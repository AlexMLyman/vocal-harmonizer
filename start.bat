@echo off
rem Opens the harmonizer in your browser. Runs setup the first time.
title Vocal Harmonizer - keep this window open while you use it; close it to quit
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  call setup.bat quiet || exit /b 1
)
echo Starting Vocal Harmonizer...
".venv\Scripts\python.exe" server.py
rem 3 = it was already running, and the browser was opened: nothing to read here
if errorlevel 3 exit /b 0
pause
