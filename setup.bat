@echo off
echo.
echo  MAHI KHAN v2 — Setup
echo  Powered by Gemini AI (Free Tier)
echo ==========================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install from https://python.org
    pause & exit /b 1
)

echo [1/2] Installing packages...
pip install sounddevice numpy scipy pyttsx3
echo.

echo [2/2] Done!
echo.
echo  ─────────────────────────────────────────
echo   BEFORE RUNNING — add your FREE API key:
echo.
echo   1. Go to: https://aistudio.google.com/app/apikey
echo   2. Click "Create API Key"
echo   3. Open main.py in Notepad
echo   4. Find:  GEMINI_API_KEY = ""
echo   5. Paste your key between the quotes
echo.
echo   Then run:
echo     python main.py          (voice mode)
echo     python main.py --text   (text mode)
echo  ─────────────────────────────────────────
echo.
pause
