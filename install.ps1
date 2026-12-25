<#
.SYNOPSIS
    MujoLab one-line installer for Windows PowerShell.

.DESCRIPTION
    Detects uv (or falls back to py -3.12 / python), delegates to scripts/bootstrap.py,
    and prepares .venv\Scripts\mujolab.exe.

.EXAMPLE
    .\install.ps1
    .\install.ps1 -Full -FetchModels -Mirror tsinghua
#>
[CmdletBinding()]
param(
    [switch]$Full,
    [switch]$FetchModels,
    [ValidateSet("", "tsinghua", "aliyun", "ustc", "pypi")]
    [string]$Mirror = "",
    [switch]$InstallUv,
    [switch]$NoUv,
    [switch]$DryRun,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host @"
MujoLab installer (Windows PowerShell)

Usage:
  .\install.ps1 [options]

Options:
  -Full               Install full vision + desktop stack (default: lightweight core ~60 MB)
  -FetchModels        Also download Robotera & MuJoCo Menagerie robot models
  -Mirror <name>      PyPI mirror preset: pypi | tsinghua | aliyun | ustc
  -InstallUv          Install uv automatically if missing (10-15s setup)
  -NoUv               Disable uv and fall back to py -3.12 / python -m venv + pip
  -DryRun             Print planned commands without modifying .venv
  -Help               Show this help message
"@
    exit 0
}

Set-Location -Path $PSScriptRoot

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($cand in @(
        (Join-Path $HOME ".local\bin\uv.exe"),
        (Join-Path $HOME ".cargo\bin\uv.exe")
    )) {
        if (Test-Path -Path $cand -PathType Leaf) { return $cand }
    }
    return $null
}

$uvBin = $null
if (-not $NoUv) {
    $uvBin = Find-Uv
    if ($uvBin) {
        Write-Host "[install] Detected uv: $uvBin"
    } elseif ($InstallUv) {
        Write-Host "[install] Installing uv..."
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        $env:PATH = "$(Join-Path $HOME '.local\bin');$(Join-Path $HOME '.cargo\bin');$env:PATH"
        $uvBin = Find-Uv
    } else {
        Write-Host "[install] Tip: pass -InstallUv to install uv for faster ~15s setup; falling back to system Python."
    }
}

$profileName = if ($Full) { "full" } else { "core" }
$bootArgs = @("scripts\bootstrap.py", "--install", "--profile", $profileName)
if ($Mirror -ne "") {
    $bootArgs += @("--mirror", $Mirror)
}
if ($FetchModels) {
    $bootArgs += "--fetch-models"
}
if ($NoUv) {
    $bootArgs += "--no-uv"
}
if ($DryRun) {
    $bootArgs += "--dry-run"
}

$ran = $false
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 --version *> $null
    if ($LASTEXITCODE -eq 0) {
        & py -3.12 @bootArgs
        $ran = $true
    }
}

if (-not $ran) {
    foreach ($cand in @("python3.12", "python", "python3")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) {
            & $cmd.Source @bootArgs
            $ran = $true
            break
        }
    }
}

if (-not $ran -and $uvBin) {
    & $uvBin run --python 3.12 python @bootArgs
    $ran = $true
}

if (-not $ran) {
    throw "Neither Python 3.12+ nor uv was found. Install Python 3.12 or re-run with -InstallUv."
}

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "MujoLab setup complete!"
Write-Host "  Start 3D Studio : .\.venv\Scripts\mujolab.exe"
Write-Host "  Open in browser : .\.venv\Scripts\mujolab.exe --open"
Write-Host "  Check env       : .\.venv\Scripts\mujolab.exe check"
Write-Host "  Fetch all robots: .\.venv\Scripts\mujolab.exe fetch --download --prepare"
