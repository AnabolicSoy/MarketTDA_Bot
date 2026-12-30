@echo off
rem Opens the program with a double click. The first time it also installs the packages in .venv

cd /d "%~dp0"
set "PYTHON=.venv\Scripts\python.exe"

if exist "%PYTHON%" goto packages
echo Preparing the program, only the first time. It takes some minutes.
py -3.13 -m venv .venv 2>nul
if not errorlevel 1 goto packages
py -3.12 -m venv .venv 2>nul
if not errorlevel 1 goto packages
echo Python 3.13 or 3.12 was not found. Install one of them from python.org and open this file again.
goto failed

:packages
rem The copy says which packages were installed: an installation that stopped half-way is done again, and so is an old one
fc /b requirements.txt .venv\installed.txt >nul 2>&1
if not errorlevel 1 goto open
"%PYTHON%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
    echo The packages could not be installed. Check the connection and open this file again. If it still fails, delete the folder .venv first.
    goto failed
)
copy /y requirements.txt .venv\installed.txt >nul

:open
"%PYTHON%" The_Market_Oracle.py
rem A crash of Python has a negative code, that "errorlevel 1" does not see
if not "%ERRORLEVEL%"=="0" goto failed
exit /b 0

:failed
pause
exit /b 1
