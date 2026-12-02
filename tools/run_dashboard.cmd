@echo off
setlocal
rem Launch the token-quota dashboard.
rem Adjust PY below if your Python interpreter lives somewhere else.

set "ROOT=%~dp0.."
set "DEPS=%ROOT%\..\pydeps"
set "PY=C:\Users\wuyoujia\AppData\Roaming\tokenworks-desktop-harness\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if not exist "%PY%" set "PY=python"

rem Keep Streamlit's config and credentials inside the workspace, and pre-create
rem the credentials file so the first-run email prompt never appears.
set "HOME=%ROOT%\..\.streamlit-home"
set "USERPROFILE=%HOME%"
if not exist "%HOME%\.streamlit" mkdir "%HOME%\.streamlit" 2>nul
if not exist "%HOME%\.streamlit\credentials.toml" (
  > "%HOME%\.streamlit\credentials.toml" echo [general]
  >> "%HOME%\.streamlit\credentials.toml" echo email = ""
)

set "PYTHONPATH=%DEPS%"
set "TMP=%ROOT%\..\.tmp"
set "TEMP=%TMP%"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
cd /d "%ROOT%"

echo Starting dashboard on http://localhost:8501
echo Press Ctrl+C to stop.

"%PY%" -m streamlit run "%ROOT%\apps\tokenpool\dashboard.py" --server.headless=false
endlocal
