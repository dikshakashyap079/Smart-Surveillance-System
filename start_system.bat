@echo off
echo Starting Smart Surveillance System...
echo.
echo Starting Backend API...
start "Backend API" cmd /k "uvicorn main:app --host 127.0.0.1 --port 8001"
echo.
echo Waiting 5 seconds for backend to start...
timeout /t 5 /nobreak > nul
echo.
echo Starting Dashboard...
start "Dashboard" cmd /k "streamlit run dashboard_enhanced.py"
echo.
echo System started! Check the opened windows.
echo Backend: http://127.0.0.1:8001
echo Dashboard: http://localhost:8502
pause
