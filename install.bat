@echo off
:: crimod Windows Installer
:: Usage: Right-click -> Run as Administrator, OR just double-click

echo ============================================================
echo   crimod - IPL Dataset Q^&A Agent Installer
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python 3.9+ not found. Please install from https://python.org
    pause
    exit /b 1
)

echo [1/3] Installing crimod from GitHub...
pip install "git+https://github.com/gurtej9602/crimod.git" --quiet
if %errorlevel% neq 0 (
    echo [ERROR] pip install failed. Try running: pip install pandas requests streamlit
    pause
    exit /b 1
)
echo       Done!

echo [2/3] Installing Python packages...
pip install pandas requests streamlit --quiet
echo       Done!

echo [3/3] Installing Ollama (optional, for AI-powered answers)...
echo       Download from: https://ollama.com/download
echo       After install, run: ollama pull llama3.2:1b
echo.

echo ============================================================
echo   Installation complete!
echo   Run 'crimod' in any terminal to start the Q^&A agent.
echo   Run 'streamlit run app.py' in the project folder for the Web UI.
echo ============================================================
pause
