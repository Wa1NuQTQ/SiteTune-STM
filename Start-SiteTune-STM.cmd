@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "SITETUNE_ENV_ROOT="
set "SITETUNE_CONDA_ROOT="
rem Search every installation before falling back to the legacy environment.
for %%E in (sitetune-stm restolo) do (
    call :find_environment "%CONDA_EXE%" "%%E"
    call :find_environment "%USERPROFILE%\miniconda3\Scripts\conda.exe" "%%E"
    call :find_environment "%USERPROFILE%\anaconda3\Scripts\conda.exe" "%%E"
)
if not defined SITETUNE_ENV_ROOT goto missing_environment
call "%SITETUNE_CONDA_ROOT%\Scripts\activate.bat" "%SITETUNE_ENV_ROOT%"
if errorlevel 1 goto activation_failed
"%SITETUNE_ENV_ROOT%\python.exe" "%~dp0main.py" %*
set "SITETUNE_EXIT_CODE=%ERRORLEVEL%"
if not "%SITETUNE_EXIT_CODE%"=="0" goto startup_failed
exit /b 0

:find_environment
if defined SITETUNE_ENV_ROOT exit /b 0
if "%~1"=="" exit /b 0
if not exist "%~1" exit /b 0
for %%I in ("%~dp1..") do set "SITETUNE_CANDIDATE_ROOT=%%~fI"
if not exist "%SITETUNE_CANDIDATE_ROOT%\envs\%~2\python.exe" exit /b 0
set "SITETUNE_CONDA_ROOT=%SITETUNE_CANDIDATE_ROOT%"
set "SITETUNE_ENV_ROOT=%SITETUNE_CONDA_ROOT%\envs\%~2"
exit /b 0

:missing_environment
echo Cannot find the Conda environment "sitetune-stm". Create it using environment.yml.
set "SITETUNE_EXIT_CODE=1"
goto startup_failed

:activation_failed
set "SITETUNE_EXIT_CODE=%ERRORLEVEL%"
echo Could not activate "%SITETUNE_ENV_ROOT%".

:startup_failed
echo SiteTune-STM could not start. Exit code: %SITETUNE_EXIT_CODE%
if not defined SITETUNE_STM_NO_PAUSE pause
exit /b %SITETUNE_EXIT_CODE%
