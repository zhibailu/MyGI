param([switch]$FrontendOnly, [switch]$PerceptionCuda)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if ($FrontendOnly) {
        & (Join-Path $projectRoot 'Start-Surface.ps1') -PrepareOnly -Development
    } else {
        $syncArguments = @('sync', '--locked', '--group', 'dev')
        if ($PerceptionCuda) {
            $syncArguments += @('--no-group', 'perception-cpu', '--group', 'perception-cuda')
        }
        & uv @syncArguments
    }
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed' }
    if (-not (Test-Path -LiteralPath 'frontend/node_modules')) {
        & npm ci --prefix frontend
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed' }
    }
    & npm run build --prefix frontend
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed' }
    if ($FrontendOnly) { return }
    $dotnetPath = Join-Path $projectRoot 'resources/tools/dotnet-sdk10/dotnet.exe'
    if (-not (Test-Path -LiteralPath $dotnetPath)) { throw 'Register the preserved resources first; see docs/development.md' }
    & $dotnetPath build tools/nav-builder/NavProbe.csproj -c Release -o artifacts/tools/nav-builder -p:RestoreLockedMode=true
    if ($LASTEXITCODE -ne 0) { throw 'Navigation tool build failed' }
    & $dotnetPath build tools/client-probe/ClientProbe.csproj -c Release -o artifacts/tools/client-probe -p:RestoreLockedMode=true
    if ($LASTEXITCODE -ne 0) { throw 'Client probe build failed' }
} finally { Pop-Location }
