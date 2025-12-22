@echo off
REM Launch the VSML Fine-Tuning Streamlit UI on Windows
REM
REM Usage:
REM   launch_ui.bat [PORT]
REM
REM Arguments:
REM   PORT    Optional port number (default: 8501)

setlocal EnableDelayedExpansion

REM Default port
REM NOTE: This port must match the port in .streamlit/config.toml for consistency
set PORT=8501

REM Parse arguments
if not "%1"=="" (
    set PORT=%1
)

echo ================================================================
echo      VSML Fine-Tuning - Interactive Streamlit UI
echo ================================================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.8 or higher.
    echo Visit: https://www.python.org/downloads/
    pause
    exit /b 1
)

REM Check if streamlit is installed
python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [WARN] Streamlit not found. Installing dependencies...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies
        pause
        exit /b 1
    )
    echo [OK] Dependencies installed
    echo.
)

REM Check if streamlit_app.py exists
if not exist "streamlit_app.py" (
    echo [ERROR] streamlit_app.py not found
    echo Make sure you're running this script from the repository root
    pause
    exit /b 1
)

echo [OK] Starting Streamlit UI...
echo.
echo Features:
echo   * Multi-page workflow interface
echo   * Visual configuration with sliders and dropdowns
echo   * Real-time dataset preview
echo   * Live training progress monitoring
echo   * Model download and export options
echo   * Mobile GGUF export for Unsloth models
echo.
echo Documentation:
echo   * Quick Start: docs\STREAMLIT_QUICKSTART.md
echo   * Full Guide:  docs\STREAMLIT_UI.md
echo.
echo Opening browser at http://localhost:%PORT%
echo.
echo Press Ctrl+C to stop the server
echo.

REM Launch Streamlit
streamlit run streamlit_app.py --server.port %PORT% --server.headless true

if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start Streamlit
    echo.
    echo Troubleshooting:
    echo   1. Make sure all dependencies are installed: pip install -r requirements.txt
    echo   2. Check if port %PORT% is already in use
    echo   3. Try a different port: launch_ui.bat 8080
    pause
    exit /b 1
)
