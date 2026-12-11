@echo off
rem One-time setup: makes a private Python environment in .venv and installs the
rem dependencies into it. Nothing else on your computer changes. Safe to run again.
setlocal
cd /d "%~dp0"

call :findpy
if defined PY goto :havepy

echo.
echo  Vocal Harmonizer needs Python 3.11, 3.12 or 3.13, and it isn't installed.
where winget >nul 2>&1 || goto :nopy
echo  It can be installed for you now: Python 3.13 from python.org, about 30 MB,
echo  just for your Windows account.
echo.
choice /c YN /m " Install Python now"
if errorlevel 2 goto :nopy
winget install -e --id Python.Python.3.13 --scope user --accept-package-agreements --accept-source-agreements
call :findpy
if defined PY goto :havepy
echo.
echo  Python was installed, but this window can't see it yet.
echo  Close this window and double-click start.bat again.
echo.
pause
exit /b 1

:nopy
echo.
echo  Install Python 3.13 from https://www.python.org/downloads/windows/
echo  ^(tick "Add python.exe to PATH" on the installer's first screen^),
echo  then double-click start.bat again.
echo.
pause
exit /b 1

:havepy
if not exist ".venv\Scripts\python.exe" (
  echo Creating a private Python environment in .venv ...
  %PY% -m venv .venv || goto :fail
)

if exist "wheels\" (
  echo Installing what the app needs from the wheels folder ^(no internet needed^) ...
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-index --find-links wheels -r requirements.txt || goto :fail
) else (
  echo Downloading what the app needs ^(about 60 MB, one time only^) ...
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --only-binary :all: -r requirements.txt || goto :fail
)

echo.
echo  Setup complete.
echo.
if not exist "%USERPROFILE%\Desktop\Vocal Harmonizer.lnk" (
  choice /c YN /n /m " Add a Vocal Harmonizer shortcut to your desktop? [Y/N] "
  if not errorlevel 2 ".venv\Scripts\python.exe" server.py --make-shortcut
  echo.
)
if "%~1"=="" (
  echo  Double-click start.bat to open the harmonizer.
  pause
)
exit /b 0

:fail
rem a half-made .venv would make start.bat skip setup next time
if exist ".venv\" rmdir /s /q ".venv"
echo.
echo  Setup didn't finish - see the messages above. Check your internet
echo  connection, then double-click start.bat to try again.
echo.
pause
exit /b 1

:findpy
set "PY="
for %%V in (3.13 3.12 3.11) do (
  if not defined PY ( py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V" )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY=python"
)
rem freshly installed by winget: not on this window's PATH yet
for %%V in (313 312 311) do (
  if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe""
)
exit /b 0
