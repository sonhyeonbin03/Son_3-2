param(
    [Parameter(Mandatory = $true)][string]$WorkspaceRoot,
    [Parameter(Mandatory = $true)][string]$DataRoot,
    [string]$Python = 'python',
    [ValidateRange(1024, 65535)][int]$Port = 8502
)

$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path -LiteralPath $WorkspaceRoot).ProviderPath
$data = (Resolve-Path -LiteralPath $DataRoot).ProviderPath
if (-not (Test-Path -LiteralPath $workspace -PathType Container)) {
    throw 'WorkspaceRoot must name a directory.'
}
if (-not (Test-Path -LiteralPath $data -PathType Container)) {
    throw 'DataRoot must name a directory.'
}
if ($Port -eq 8501) {
    throw 'Port 8501 is reserved for the existing review viewer.'
}
$entry = Join-Path $PSScriptRoot 'streamlit_app.py'
& $Python -B -X utf8 -m streamlit run $entry --server.address 127.0.0.1 --server.port $Port --browser.gatherUsageStats false -- --workspace-root $workspace --data-root $data
if ($LASTEXITCODE -ne 0) {
    throw 'Fixed B0 review ended with an error.'
}
