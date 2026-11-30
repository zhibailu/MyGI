param([switch]$PerceptionCuda)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
& (Join-Path $projectRoot 'tools/Build-MyGI.ps1') -PerceptionCuda:$PerceptionCuda
if ($LASTEXITCODE -ne 0) { throw 'Project build failed' }
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'The project environment is missing. Run uv sync once to install it.'
}
& $pythonPath -m mygi --project $projectRoot serve
