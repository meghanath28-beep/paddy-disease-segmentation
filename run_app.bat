@echo off
cd /d "%~dp0"
set KERAS_HOME=%~dp0.keras_cache
set MPLCONFIGDIR=%~dp0.mplcache
.\.venv\Scripts\streamlit.exe run app.py
pause
