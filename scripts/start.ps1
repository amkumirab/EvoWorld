# Start EvoWorld Backend + Frontend locally on localhost (127.0.0.1)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

$PyExe = Join-Path $Root ".venv\Scripts\python.exe"
if (!(Test-Path $PyExe)) {
    throw "Python virtual environment not found at $PyExe. Create it with: python -m venv .venv; .\.venv\Scripts\pip.exe install -r backend\requirements.txt"
}
if (!(Test-Path (Join-Path $Root "frontend\node_modules"))) {
    throw "Frontend dependencies not found. Run: cd frontend; npm ci"
}

Write-Host "Starting EvoWorld Backend (http://127.0.0.1:8000)..." -ForegroundColor Cyan
$backend = Start-Process -FilePath $PyExe `
    -ArgumentList "-m", "uvicorn", "backend.api.server:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root -PassThru

Write-Host "Starting EvoWorld Frontend (http://127.0.0.1:5173)..." -ForegroundColor Green
$frontend = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173" `
    -WorkingDirectory "$Root\frontend" -PassThru

Write-Host "Press Ctrl+C to stop both services." -ForegroundColor Yellow
try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    if (!$backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    if (!$frontend.HasExited) { Stop-Process -Id $frontend.Id -Force }
}
