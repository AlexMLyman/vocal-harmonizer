@echo off
rem Downloads every dependency into .\wheels so setup.bat can install with no internet.
rem Handy for a release zip. Needs setup.bat to have been run once.
cd /d "%~dp0\.."
".venv\Scripts\python.exe" -m pip download --only-binary :all: -r requirements.txt -d wheels
echo Done: wheels\ now holds everything setup.bat needs offline.
pause
