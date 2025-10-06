@echo off
echo =========================================
echo   Starting Smart Surveillance System...
echo =========================================

:: Start FastAPI backend
start cmd /k "uvicorn main:app --host 127.0.0.1 --port 8000 --reload"

:: Wait 5 seconds for FastAPI to start
timeout /t 5 >nul

:: Start Streamlit frontend
start cmd /k "streamlit run dashboard.py"

echo Both FastAPI (port 8000) and Streamlit (port 8501) are now running!
echo Open http://localhost:8501 in your browser.
