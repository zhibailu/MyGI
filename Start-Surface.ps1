param([switch]$PrepareOnly, [switch]$Development)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$previousEnvironment = $env:UV_PROJECT_ENVIRONMENT
$previousPythonPath = $env:PYTHONPATH
Push-Location -LiteralPath $projectRoot
try {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $projectRoot '.venv-navigation'
    if ($Development) {
        & uv sync --locked --only-group navigation --only-group dev
    } else {
        & uv sync --locked --only-group navigation
    }
    if ($LASTEXITCODE -ne 0) { throw 'Navigation dependency installation failed' }
    if ($PrepareOnly) { return }
    $env:PYTHONPATH = Join-Path $projectRoot 'src'
    & (Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts/python.exe') -X utf8 -m uvicorn mygi.surface_app:create_app --factory --host 127.0.0.1 --port 8788
} finally {
    $env:UV_PROJECT_ENVIRONMENT = $previousEnvironment
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
