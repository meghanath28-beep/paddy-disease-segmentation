@echo off
setlocal
cd /d "%~dp0"

echo ========================================================
echo Paddy Plant Disease Segmentation - Setup for New Laptop
echo ========================================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH!
    echo Please install Python 3.10, 3.11, or 3.12 from python.org or Microsoft Store.
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo Creating virtual environment (.venv)...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create venv.
        pause
        exit /b 1
    )
)

echo Installing required packages (TensorFlow, Streamlit, etc.)...
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install packages.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo Setup complete! Starting Streamlit App...
echo ========================================================
echo.
set KERAS_HOME=%~dp0.keras_cache
set MPLCONFIGDIR=%~dp0.mplcache
.\.venv\Scripts\streamlit.exe run app.py
pause
