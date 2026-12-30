@echo off
rem Opens the program with a double click. The first time it also installs the packages of the window in .venv

setlocal
rem Not cd, it can not enter a network folder. pushd gives such a folder a letter until popd
pushd "%~dp0"
set "PYTHON=.venv\Scripts\python.exe"
rem Some programs leave these set for their own Python, and every other one then takes the packages of that one
set "PYTHONHOME="
set "PYTHONPATH="
rem Python says it when it compiles a file of POT, and there is nothing to do about it here
set "PYTHONWARNINGS=ignore::SyntaxWarning"

rem Inside a ZIP, Windows takes out only the file that is opened
if not exist requirements-window.txt (
    echo The other files of the program are not here. If this is inside a ZIP, extract all of it first and open the file in the new folder.
    goto failed
)

if exist "%PYTHON%" goto packages
echo Preparing the program, only the first time. It takes some minutes.
rem Some packages only exist for x64, not for the Python of 32 bits nor for the one of ARM processors, which can use the x64 one
set "FITS=import sys, sysconfig; sys.exit(sysconfig.get_platform() != 'win-amd64' or not (3, 12) <= sys.version_info[:2] <= (3, 14))"
rem Not every installation has py, the one of the Microsoft Store only has python. With call, because it can be another .bat
set "FOUND="
for %%p in ("py -3.13" "py -3.12" "py -3.14" "python" "py -3.13-64" "py -3.12-64" "py -3.14-64") do (
    call %%~p -c "%FITS%" >nul 2>&1 && set "FOUND=1" && call %%~p -m venv .venv 2>nul && goto packages
)
rem The install manager that python.org gives since 2025 installs a missing version when it is asked with exec. The older py does not know it
if not defined FOUND call py exec -3.14-64 -m venv .venv 2>nul && goto packages
echo The folder .venv could not be created. Install Python 3.14, 3.13 or 3.12 from python.org, the x64 one also on a computer with an ARM processor, or move this folder to one where you can write, and open this file again.
goto failed

:packages
"%PYTHON%" -c "" >nul 2>&1
rem A crash of Python has a negative code, that "errorlevel 1" does not see
if not "%ERRORLEVEL%"=="0" (
    echo The Python that .venv uses does not start, it may have been uninstalled. Delete the folder .venv and open this file again.
    goto failed
)
rem The copy says which packages were installed: an installation that stopped half-way is done again, and so is an old one
fc /b requirements-window.txt .venv\installed.txt >nul 2>&1
if not errorlevel 1 goto open
(
    rem pip takes a package as installed before all its files are there. One without RECORD was cut in the middle, this lets pip install it again
    for /d %%d in (.venv\Lib\site-packages\*.dist-info) do if not exist "%%d\RECORD" rmdir /s /q "%%d"
    rem Compiling the thousands of files that the program never uses took most of the time. Python compiles the others when it needs them
    "%PYTHON%" -m pip install --disable-pip-version-check --no-compile -r requirements-window.txt
) 9>.venv\installing.txt
rem The line above keeps that file open until pip ends, so a second window can not install in the same folder at the same time
if not "%ERRORLEVEL%"=="0" (
    echo The packages could not be installed. If another window is installing them, wait for it. Otherwise check the connection and open this file again. If it still fails, delete the folder .venv first.
    goto failed
)
copy /y requirements-window.txt .venv\installed.txt >nul

:open
echo Opening the program, it takes some seconds.
"%PYTHON%" The_Market_Oracle.py
if not "%ERRORLEVEL%"=="0" goto failed
popd
exit /b 0

:failed
pause
popd
exit /b 1
