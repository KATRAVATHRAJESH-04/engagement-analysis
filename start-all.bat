@echo off
echo ===================================================
echo   Starting Multilingual AI Video Conferencing Platform
echo ===================================================
echo.

echo [1/4] Starting BharatVoiceAI on port 8000...
start "BharatVoiceAI (Port 8000)" cmd /k "cd bharatvoiceai && python -m uvicorn api.main:app --host 127.0.0.1 --port 8000"

timeout /t 2 /nobreak >nul

echo [2/4] Starting Engagement AI on port 8002...
start "Engagement AI (Port 8002)" cmd /k "cd engagement-ai && python -m uvicorn app.main:app --host 127.0.0.1 --port 8002"

timeout /t 2 /nobreak >nul

echo [3/4] Starting Backend Server on port 4000...
start "Backend Server (Port 4000)" cmd /k "cd server && npm run dev"

timeout /t 2 /nobreak >nul

echo [4/4] Starting Next.js Frontend on port 3000...
start "Next.js Frontend (Port 3000)" cmd /k "npm run dev"

echo.
echo All services launched!
echo Access the frontend at: http://localhost:3000
echo ===================================================
pause
