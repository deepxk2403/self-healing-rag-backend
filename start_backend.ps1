# Start the Self-Healing RAG Backend (Windows / PowerShell)
Write-Host "Starting Self-Healing RAG Backend..." -ForegroundColor Cyan

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# Create virtual environment if missing
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
}

# Activate virtual environment
& ".\.venv\Scripts\Activate.ps1"

# Install dependencies if FastAPI is not present
python -c "import fastapi" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing dependencies (this may take a while)..." -ForegroundColor Yellow
    pip install -r requirements.txt
}

# Warn if .env is missing
if (-not (Test-Path ".env")) {
    Write-Host "WARNING: .env not found. Copy .env.example to .env and add OPENAI_API_KEY." -ForegroundColor Red
}

Write-Host "Backend starting on http://localhost:8000" -ForegroundColor Green
Write-Host "API docs: http://localhost:8000/docs" -ForegroundColor Green
python api_server.py
