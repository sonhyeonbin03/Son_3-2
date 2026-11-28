# Pure ASCII PowerShell launcher (avoid Windows PowerShell legacy Korean codepage bugs)
# Default: legacy frozen Test/B1 viewer (8501), unchanged.
# Explicit opt-in: fixed B0 train/val viewer via its existing launcher.
# Example: .\run_windows.ps1 -Mode FixedB0 -WorkspaceRoot 'C:\VT-workspace' -DataRoot 'D:\VTaC\1.1' -Python 'C:\Python\python.exe'
param(
    [ValidateSet('FrozenTest', 'FixedB0')][string]$Mode = 'FrozenTest',
    [string]$WorkspaceRoot,
    [string]$DataRoot,
    [string]$Python = 'python',
    [ValidateRange(1024, 65535)][int]$Port = 8502
)

$ErrorActionPreference = 'Stop'
if ($Mode -eq 'FixedB0') {
    if ([string]::IsNullOrWhiteSpace($WorkspaceRoot) -or [string]::IsNullOrWhiteSpace($DataRoot)) {
        throw 'FixedB0 requires explicit WorkspaceRoot and DataRoot.'
    }
    if ($Port -eq 8501) {
        throw 'Port 8501 is reserved for the existing frozen Test viewer.'
    }
    $fixedLauncher = Join-Path $PSScriptRoot 'fixed_b0_review\run_windows.ps1'
    if (-not (Test-Path -LiteralPath $fixedLauncher -PathType Leaf)) {
        throw 'Fixed B0 launcher is missing.'
    }
    # Preserve the separate environment and binding checks of the B0 launcher.
    & $fixedLauncher -WorkspaceRoot $WorkspaceRoot -DataRoot $DataRoot -Python $Python -Port $Port
    return
}
foreach ($argument in @('WorkspaceRoot', 'DataRoot', 'Python', 'Port')) {
    if ($PSBoundParameters.ContainsKey($argument)) {
        throw "$argument is available only with -Mode FixedB0."
    }
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root
$venv = Join-Path $root '.venv'
$py = Join-Path $venv 'Scripts\python.exe'
if (!(Test-Path -LiteralPath $py)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3 -m venv $venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv $venv
    } else {
        throw 'Python 3 is not installed. Install Python 3.10+ first.'
    }
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create a Python venv.' }
}
if (!(Test-Path -LiteralPath $py)) {throw 'Python venv missing'}
Write-Host '[VTaC Review] Installing required web packages...' -ForegroundColor Cyan
& $py -m pip install -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE -ne 0) {throw 'Package installation failed. Check the terminal output.'}
Write-Host '[VTaC Review] Starting local-only web at http://127.0.0.1:8501' -ForegroundColor Green
& $py -m streamlit run (Join-Path $root 'app\streamlit_app.py') --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
if ($LASTEXITCODE -ne 0) {throw 'Streamlit terminated with an error.'}
