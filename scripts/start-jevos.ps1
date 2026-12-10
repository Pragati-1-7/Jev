# Start the Jev OS decision server (http://127.0.0.1:8017) used by JEV Lab's Speed Test page.
# The program and model live in vendor\jevos\jev (not in git); see docs/JEVOS.md to set them up.
$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot '..\vendor\jevos\jev'
$exe = Join-Path $dir 'jev.exe'
if (-not (Test-Path $exe)) { throw "Jev OS not found at $exe. See docs\JEVOS.md." }
if (-not (Test-Path (Join-Path $dir 'model\openvino_model.xml'))) { throw "Jev OS model missing in $dir\model. See docs\JEVOS.md." }
Write-Host "Starting Jev OS on http://127.0.0.1:8017 (Ctrl+C to stop)"
Push-Location $dir
try { & $exe serve } finally { Pop-Location }
