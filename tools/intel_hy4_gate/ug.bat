@echo off
setlocal enabledelayedexpansion
rem ug.bat TAG "<extra args>": the Hy4 gate's Intel side (Windows): both bases through --kld BASE --kld-save
rem rh1\gate\TAG_g6.kld / TAG_g4k.kld (+ .out).  Holds the lock (lk.bat).  The bases are made once (mkbase.py base).
set PY=C:\Users\manoel\maya-intel-app\.venv\Scripts\python.exe
set GD=C:\Users\manoel\rh1\gate
if not exist %GD% mkdir %GD%
cd /d C:\Users\manoel\maya-intel-hy4
if not exist %GD%\g6.base %PY% -I tools\intel_hy4_gate\mkbase.py base 2048 %GD%\g6.base readme ja changelog cpp py models
if not exist %GD%\g4k.base %PY% -I tools\intel_hy4_gate\mkbase.py base 4096 %GD%\g4k.base setup4k
call C:\Users\manoel\rh1\lk.bat
set M=C:\Users\manoel\Maya-data\models\Hy4-Flash-Maya-XS\maya-hy4
for %%B in (g6 g4k) do (
  echo RUN %1 %%B START !TIME!
  build-sycl\maya-hy4.exe --pack %M% --kld %GD%\%%B.base --kld-save %GD%\%1_%%B.kld --max-context 4096 --vision off --drafting off %~2 > %GD%\%1_%%B.out 2>&1
  echo RUN %1 %%B EXIT !ERRORLEVEL! !TIME!
)
del C:\Users\manoel\uranus-gpu.lock
echo UG_DONE %TIME%
