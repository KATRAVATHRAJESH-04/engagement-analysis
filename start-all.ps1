Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "  Starting Multilingual AI Video Conferencing Platform" -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""

$root = $PSScriptRoot
if (-not $root) { $root = (Get-Location).Path }

Write-Host "[1/4] Starting BharatVoiceAI on port 8000..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\bharatvoiceai'; python -m uvicorn api.main:app --host 127.0.0.1 --port 8000"

Start-Sleep -Seconds 2

Write-Host "[2/4] Starting Engagement AI on port 8002..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\engagement-ai'; python -m uvicorn app.main:app --host 127.0.0.1 --port 8002"

Start-Sleep -Seconds 2

Write-Host "[3/4] Starting Backend Server on port 4000..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\server'; npm run dev"

Start-Sleep -Seconds 2

Write-Host "[4/4] Starting Next.js Frontend on port 3000..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root'; npm run dev"

Write-Host ""
Write-Host "All 4 services are launching in separate windows." -ForegroundColor Yellow
Write-Host "Open http://localhost:3000 in your browser." -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
