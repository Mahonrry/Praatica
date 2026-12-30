@echo off
rem ---------------------------------------------------------------------------
rem  Praatica launcher for Windows.
rem
rem  On first launch, Praatica sets up a local environment (.venv) with
rem  its dependencies. Later launches reuse that environment.
rem  Downloaded components stay in this folder.
rem
rem  Keep this file in ASCII so the Windows console can display the
rem  messages correctly across different system languages.
rem ---------------------------------------------------------------------------
setlocal EnableExtensions DisableDelayedExpansion
title Praatica
cd /d "%~dp0" || goto error_carpeta

rem  Check that the launcher is still with the other files. It might have
rem  been opened from inside the ZIP or copied to another folder on its own.
if not exist "requirements.txt" goto error_carpeta
if not exist "praatica\__main__.py" goto error_carpeta

set "PY=.venv\Scripts\python.exe"
set "PYW=.venv\Scripts\pythonw.exe"
set "LISTO=.venv\praatica-listo.txt"
set "UVDIR=.herramientas\uv"
rem  Pin the uv version and verify the download against its SHA-256 checksum.
set "UV_VERSION=0.13.14"
set "UV_SHA256=6590eab7ee7abf178b34ac8213e3b9ecff61c79c04a4f84cc381481cd0269113"
set "UV_PYTHON=3.12"
set "BASE="

rem  Keep the uv and pip download caches in this folder.
set "UV_PYTHON_INSTALL_DIR=%CD%\.herramientas\python"
set "UV_CACHE_DIR=%CD%\.herramientas\cache-uv"
set "PIP_CACHE_DIR=%CD%\.herramientas\cache-pip"

rem --- Open Praatica if the environment is ready --------------------------------
if not exist ".venv" goto preparar
call :entorno_sirve
if errorlevel 1 goto conservar
if not exist "%LISTO%" goto preparar
rem  The marker contents are read as text and never executed by cmd.
"%PY%" -I -c "from pathlib import Path; p=Path('.venv/praatica-listo.txt'); raise SystemExit(0 if Path(p.read_text(encoding='utf-8').strip()) == Path.cwd() else 1)" >nul 2>nul
if not errorlevel 1 goto abrir

:conservar
echo.
set "ANTERIOR=.venv.anterior-%RANDOM%-%RANDOM%"
ren ".venv" "%ANTERIOR%" || goto error_entorno
echo   Saved the previous environment in %ANTERIOR%.

:preparar
echo.
echo   Setting up Praatica for the first time.
echo   This takes a few minutes and requires an internet connection.
echo.

if exist "%PY%" goto instalar

rem  On Windows ARM, Praat needs an x86-64 build of Python. Windows 11
rem  can run it through emulation. Download a local copy because the system
rem  Python may be an ARM build.
set "ARQ=%PROCESSOR_ARCHITECTURE%"
if defined PROCESSOR_ARCHITEW6432 set "ARQ=%PROCESSOR_ARCHITEW6432%"
if /i "%ARQ%"=="ARM64" set "UV_PYTHON=cpython-3.12-windows-x86_64-none"
if /i "%ARQ%"=="ARM64" goto descargar_uv

rem --- 1) Check installed Python versions (3.10 to 3.14) in order of preference ---
for %%V in (3.12 3.13 3.11 3.10 3.14) do call :probar_py %%V
if defined BASE goto crear_con_python

call python -I -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>nul
if not errorlevel 1 set "BASE=python"
if defined BASE goto crear_con_python

rem --- 2) Use uv to download Python if needed -----------------------------------
:descargar_uv
echo   Praatica needs a compatible version of Python.
echo   Downloading a copy just for Praatica into this folder.
echo.
if exist "%UVDIR%\uv.exe" goto crear_con_uv
if not exist "%UVDIR%" mkdir "%UVDIR%"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $zip=Join-Path $env:TEMP ([guid]::NewGuid().ToString()+'.zip'); try { Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/%UV_VERSION%/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip; if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne '%UV_SHA256%') { throw 'SHA-256' }; Expand-Archive -Force -LiteralPath $zip -DestinationPath '.herramientas\uv' } finally { Remove-Item -LiteralPath $zip -ErrorAction SilentlyContinue }"
if errorlevel 1 goto error_descarga
if not exist "%UVDIR%\uv.exe" for /r "%UVDIR%" %%F in (uv.exe) do if exist "%%F" copy /y "%%F" "%UVDIR%\uv.exe" >nul
if not exist "%UVDIR%\uv.exe" goto error_descarga

:crear_con_uv
echo   Downloading Python...
call "%UVDIR%\uv.exe" venv --seed --python %UV_PYTHON% .venv
if errorlevel 1 goto error_entorno
goto instalar

:crear_con_python
echo   Creating the environment with %BASE%...
call %BASE% -I -m venv .venv
if errorlevel 1 goto error_entorno

:instalar
call :entorno_sirve
if errorlevel 1 goto error_entorno
echo   Downloading Praat, Qt and audio components. This may take a few minutes...
echo.
call "%PY%" -I -m pip --require-virtualenv install --disable-pip-version-check --no-warn-script-location -r requirements.txt
if errorlevel 1 goto error_componentes
call "%PY%" -c "import parselmouth, PySide6, sounddevice, numpy, imageio_ffmpeg"
if errorlevel 1 goto error_componentes
"%PY%" -I -c "from pathlib import Path; Path('.venv/praatica-listo.txt').write_text(str(Path.cwd())+'\n', encoding='utf-8')"
if errorlevel 1 goto error_entorno
echo.
echo   Setup complete. Opening Praatica...

:abrir
if not exist "%PYW%" set "PYW=%PY%"
start "" "%PYW%" -m praatica
endlocal
exit /b 0

:entorno_sirve
if not exist ".venv\pyvenv.cfg" exit /b 1
if not exist "%PY%" exit /b 1
"%PY%" -I -c "import sys, pathlib, pip; raise SystemExit(0 if sys.prefix != sys.base_prefix and pathlib.Path(sys.prefix).samefile('.venv') else 1)" >nul 2>nul
exit /b %errorlevel%

:probar_py
if defined BASE exit /b 0
call py -%1 -I -c "import sys" >nul 2>nul
if not errorlevel 1 set "BASE=py -%1"
exit /b 0

:error_carpeta
echo.
echo   Keep this launcher in the same folder as the rest of Praatica.
echo   If you opened it inside the ZIP file, right-click the ZIP, choose
echo   "Extract All" and open the launcher from the extracted folder.
goto fin_error

:error_descarga
echo.
echo   The download failed. Check your internet connection and open this file
echo   again. If the problem persists, install Python 3.12 from
echo   https://www.python.org/downloads/ and try again.
goto fin_error

:error_entorno
echo.
echo   Praatica could not create its environment in this folder.
echo   Move the entire folder somewhere you can write to, such as
echo   Documents, and open this file again.
goto fin_error

:error_componentes
echo.
echo   Praatica could not download or install the components. Check your
echo   internet connection and open this file again to resume setup.
goto fin_error

:fin_error
echo.
pause
endlocal
exit /b 1
