@echo off
rem SPDX-License-Identifier: MIT
setlocal EnableExtensions
chcp 65001 >nul 2>nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
rem The source bootstrap sets the console title from APP_TITLE.
cd /d "%~dp0" || exit /b 1

set "PY="
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -I -c "import pip, sys; sys.exit(sys.version_info < (3, 10) or sys.maxsize <= 2**32)" >nul 2>nul
  if not errorlevel 1 set "PY=.venv\Scripts\python.exe"
)
if not defined PY call :findpy
if not defined PY (
  echo MayaEngine requires 64-bit Python 3.10 or newer. 1>&2
  echo   winget install -e --id Python.Python.3.12 --scope user 1>&2
  if not "%MAYA_NO_PAUSE%"=="1" pause
  endlocal & exit /b 1
)
%PY% -I -X utf8 maya_app\tui\__init__.py --source %*
if not errorlevel 1 set "PY=.venv\Scripts\python.exe"
%PY% -X utf8 maya.py %*
set "RC=%errorlevel%"
if not "%RC%"=="0" if not "%MAYA_NO_PAUSE%"=="1" pause
endlocal & exit /b %RC%

:findpy
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PY=py -3"
  goto :eof
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PY=python"
  goto :eof
)
for %%V in (314 313 312 311 310) do (
  if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PY="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe""
      goto :eof
    )
  )
)
goto :eof
