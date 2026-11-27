# Pure ASCII PowerShell launcher (avoid Windows PowerShell legacy Korean codepage bugs)
$ErrorActionPreference = 'Stop'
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
