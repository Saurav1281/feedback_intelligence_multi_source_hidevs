@echo off
TITLE Feedback Intelligence System Launcher
COLOR 0A

echo ===================================================
echo   Multi-Source Feedback Intelligence System
echo ===================================================
echo.

:: Check if python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python and try again.
    pause
    exit /b
)

echo [1/2] Checking/Installing dependencies...
pip install -r requirements.txt

echo.
echo [2/2] Launching Streamlit Dashboard...
echo.
streamlit run app.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Failed to start Streamlit.
    pause
)

pause
