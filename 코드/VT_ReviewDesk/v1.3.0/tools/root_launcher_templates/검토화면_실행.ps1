param([int]$Port = 8502, [switch]$OpenBrowser = $true, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$launcher = [System.IO.Path]::Combine($PSScriptRoot, '코드\VT_ReviewDesk\v1.3.0\launch_1.3.ps1')
if (-not [System.IO.File]::Exists($launcher)) {
    throw '개인 프로젝트 루트의 코드\VT_ReviewDesk\v1.3.0\launch_1.3.ps1을 찾지 못했습니다.'
}
$global:LASTEXITCODE = 0
& $launcher -Port $Port -OpenBrowser:($OpenBrowser -and -not $NoBrowser) -NoBrowser:$NoBrowser
exit $LASTEXITCODE
