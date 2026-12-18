@echo off
rem r7run.bat <group> <seq> <tok|bat> : one teacher-forced score run of maya.exe (relay 7); env.bat called ONCE by the
rem caller.  tok = every position through the token path (MAYA_GLM_SCORE=0); bat = the context of seqs\list.txt
rem through the prompt path (MAYA_GLM_SCORE_PREFILL=1) and the tail scored token by token.  The caller sets PF
rem (--prefill, default auto) and the group's settings (MAYA_GLM_CPU_LANE, MAYA_GLM_INTEL_Q8_ROWS, MAYA_SYCL_GEMM).
rem The full dump (work\) is reduced to the top 64 a position (out\<group>_<seq>.t64) and deleted at once.
setlocal
set G=%1
set P=%2
set MODE=%3
set R=C:\Users\manoel\r26g\r7
set PY=C:\Users\manoel\maya-intel-app\.venv\Scripts\python.exe
if not exist %R%\out mkdir %R%\out
if not exist %R%\work mkdir %R%\work
for /f "tokens=2,3" %%a in ('findstr /b /c:"%P% " %R%\seqs\list.txt') do (
  set N=%%a
  set C=%%b
)
if "%MODE%"=="tok" set C=0
if "%PF%"=="" set PF=auto
if "%MODE%"=="tok" set PF=0
set MAYA_GLM_NO_MTP=1
set MAYA_GLM_NO_SPEC=1
set MAYA_GLM_KDA_GRAPH=0
set MAYA_GLM_DSA_FFN_GRAPH=0
set MAYA_GLM_SCORE=%C%
set MAYA_GLM_SCORE_DUMP=%R%\work\%G%_%P%.dump
set MAYA_GLM_SCORE_PREFILL=
if "%MODE%"=="bat" set MAYA_GLM_SCORE_PREFILL=1
set O=%R%\out\%G%_%P%.out
echo run %G% %P% start %TIME% mode=%MODE% c=%C% n=%N% pf=%PF% lane=%MAYA_GLM_CPU_LANE% q8=%MAYA_GLM_INTEL_Q8_ROWS% gemm=%MAYA_SYCL_GEMM%
echo run %G% %P% start %TIME% mode=%MODE% c=%C% n=%N% pf=%PF% lane=%MAYA_GLM_CPU_LANE% q8=%MAYA_GLM_INTEL_Q8_ROWS% gemm=%MAYA_SYCL_GEMM% > %O%
C:\Users\manoel\maya-intel-glm\build-sycl\maya.exe --glm-pack C:\Users\manoel\Maya-data\models\Maya-XS-IQ1_S\pack --tokens-file %R%\seqs\%P%.ids --max-new 1 --max-context 16384 --expert-cache auto --prefill %PF% --kv-streaming off --kv int8 >> %O% 2>&1
echo RUN_EXIT %ERRORLEVEL% %TIME% >> %O%
if exist %MAYA_GLM_SCORE_DUMP% (
  %PY% %R%\red.py %MAYA_GLM_SCORE_DUMP% %R%\out\%G%_%P%.t64 >> %O% 2>&1
  del %MAYA_GLM_SCORE_DUMP%
)
echo run %G% %P% end %TIME%
endlocal
