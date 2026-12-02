# One-command dev launcher for CausalTwin (Backend + Investigation Board Frontend)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "[CausalTwin] Starting FastAPI backend on http://127.0.0.1:8000 ..."
$backend = Start-Process -FilePath "python" -ArgumentList "-m uvicorn backend.main:app --host 127.0.0.1 --port 8000" -PassThru -NoNewWindow

try {
    Set-Location (Join-Path $Root "frontend")
    Write-Host "[CausalTwin] Starting Investigation Board UI on http://localhost:5173 ..."
    npm run dev
} finally {
    if ($backend -and !$backend.HasExited) {
        Stop-Process -Id $backend.Id -Force
    }
}
