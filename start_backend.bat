@echo off
echo Starting Smart Surveillance Backend...
uvicorn main:app --host 127.0.0.1 --port 8001
pause
