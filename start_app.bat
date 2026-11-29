@echo off
rem Double-click to start the web app: checks Ollama, starts it if needed,
rem then opens the app in the browser (http://localhost:8501).
rem Close this window to stop the app.

cd /d "%~dp0"
title Grounded Manga Agent

if not exist ".venv\Scripts\streamlit.exe" (
    echo The Python environment is missing. In this folder, run once:
    echo   python -m venv .venv
    echo   .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

curl -s -m 3 http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo Starting Ollama...
    if exist "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" (
        start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
    ) else (
        echo Ollama is not installed where expected. Start it from the Start menu.
    )
    rem Wait up to about 30 seconds for Ollama to answer.
    for /l %%i in (1,1,15) do (
        curl -s -m 2 http://localhost:11434/api/tags >nul 2>&1 && goto ollama_ready
        timeout /t 2 /nobreak >nul
    )
    echo Ollama did not answer. The app will open, but the local model will not work until Ollama runs.
)
:ollama_ready

if not defined GOOGLE_BOOKS_API_KEY echo Note: GOOGLE_BOOKS_API_KEY is not set, so prices will not show.

echo Opening the app in your browser. Close this window to stop it.
".venv\Scripts\streamlit.exe" run app.py --server.headless false
pause
