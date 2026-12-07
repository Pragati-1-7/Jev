# JEV Lab: one-command launcher (Windows PowerShell)
#   .\start.ps1            build what's missing, then open the dashboard
#   .\start.ps1 -Rerun     also re-run the full experiment (~3 min)
param([switch]$Rerun, [int]$Port = 8000)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Green }

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv is not installed: https://docs.astral.sh/uv/' }
Step 'Python dependencies (uv sync)'
uv sync --extra dev
if ($LASTEXITCODE -ne 0) { throw 'uv sync failed' }

if (-not (Test-Path 'web\dist\index.html')) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw 'Dashboard not built and Node.js/npm is not installed: https://nodejs.org' }
    Step 'Building the dashboard (first run only)'
    Push-Location web
    npm install
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw 'npm install failed' }
    npm run build
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw 'npm run build failed' }
    Pop-Location
}

$env:PYTHONIOENCODING = 'utf-8'
$runArgs = @('run', 'jev-lab', '--port', $Port)
if ($Rerun) { $runArgs += '--rerun' }
Step "Starting JEV Lab on http://localhost:$Port (Ctrl+C to stop)"
uv @runArgs
