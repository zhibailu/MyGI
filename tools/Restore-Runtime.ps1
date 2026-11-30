param(
    [string]$ArchiveDirectory = $PSScriptRoot,
    [string]$Destination = (Join-Path $ArchiveDirectory 'MyGI')
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
function Get-Sha256([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    $hash = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($hash.ComputeHash($stream)).Replace('-', '') }
    finally { $hash.Dispose(); $stream.Dispose() }
}
$archiveRoot = (Resolve-Path -LiteralPath $ArchiveDirectory).Path
$destinationPath = [IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $destinationPath) {
    throw 'Choose a new destination directory; existing files will not be overwritten.'
}
$manifest = Get-Content -LiteralPath (Join-Path $archiveRoot 'download.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($manifest.format -ne 'mygi-download-v1' -or @($manifest.parts).Count -eq 0) {
    throw 'Unsupported or empty download manifest.'
}
$parent = Split-Path -Parent $destinationPath
[IO.Directory]::CreateDirectory($parent) | Out-Null
$temporary = Join-Path $parent ('.mygi-install-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($temporary) | Out-Null
try {
    $zipPath = Join-Path $temporary 'runtime.zip'
    $output = [IO.File]::Create($zipPath)
    try {
        foreach ($part in $manifest.parts) {
            if ([IO.Path]::GetFileName($part.name) -ne $part.name -or $part.name -match '[:\\/]') {
                throw 'Invalid download part name.'
            }
            $path = Join-Path $archiveRoot $part.name
            if ((Get-Item -LiteralPath $path).Length -ne $part.bytes -or
                (Get-Sha256 $path) -ne $part.sha256) {
                throw ('Download part failed verification: ' + $part.name)
            }
            Write-Host ('Verified ' + $part.name)
            $inputStream = [IO.File]::OpenRead($path)
            try { $inputStream.CopyTo($output) } finally { $inputStream.Dispose() }
        }
    } finally { $output.Dispose() }
    if ((Get-Item -LiteralPath $zipPath).Length -ne $manifest.archive_bytes -or
        (Get-Sha256 $zipPath) -ne $manifest.archive_sha256) {
        throw 'The reconstructed archive failed verification.'
    }
    $payload = Join-Path $temporary 'payload'
    [IO.Directory]::CreateDirectory($payload) | Out-Null
    $payloadRoot = [IO.Path]::GetFullPath($payload) + [IO.Path]::DirectorySeparatorChar
    $zip = [IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        foreach ($entry in $zip.Entries) {
            $target = [IO.Path]::GetFullPath((Join-Path $payload $entry.FullName))
            if ($entry.FullName -match '[:\\]' -or
                -not $target.StartsWith($payloadRoot, [StringComparison]::OrdinalIgnoreCase)) {
                throw ('Unsafe archive path: ' + $entry.FullName)
            }
            if ($entry.FullName.EndsWith('/')) {
                [IO.Directory]::CreateDirectory($target) | Out-Null
            } else {
                [IO.Directory]::CreateDirectory((Split-Path -Parent $target)) | Out-Null
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target)
            }
        }
    } finally { $zip.Dispose() }
    Move-Item -LiteralPath $payload -Destination $destinationPath
    Write-Host ('Installed to ' + $destinationPath)
    Write-Host 'Run Start-Surface.ps1 in that folder. No map preprocessing is required.'
} finally {
    $resolvedTemporary = [IO.Path]::GetFullPath($temporary)
    if ((Split-Path -Parent $resolvedTemporary) -eq $parent -and
        (Split-Path -Leaf $resolvedTemporary) -match '^\.mygi-install-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $resolvedTemporary -Recurse -Force
    }
}
