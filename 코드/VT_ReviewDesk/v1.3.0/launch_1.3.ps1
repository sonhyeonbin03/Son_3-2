param([int]$Port = 8502, [switch]$OpenBrowser, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
function Get-LocalSha256 {
    param([Parameter(Mandatory=$true)][string]$LiteralPath)
    $fileStream = $null
    $digestAlgorithm = $null
    try {
        $fileStream = [System.IO.File]::OpenRead($LiteralPath)
        $digestAlgorithm = [System.Security.Cryptography.SHA256]::Create()
        return [System.BitConverter]::ToString($digestAlgorithm.ComputeHash($fileStream)).Replace('-', '').ToLowerInvariant()
    }
    finally {
        if ($null -ne $fileStream) { $fileStream.Dispose() }
        if ($null -ne $digestAlgorithm) { $digestAlgorithm.Dispose() }
    }
}
$release = $PSScriptRoot
$workspace = $release
while (-not (Test-Path -LiteralPath (Join-Path $workspace '공통환경\shared_python.json') -PathType Leaf)) {
    $parent = Split-Path -Parent $workspace
    if (-not $parent -or $parent -eq $workspace) { throw '공유 Python 연결 기록이 있는 개인 프로젝트 루트를 찾지 못했습니다.' }
    $workspace = $parent
}
if ($Port -lt 1024 -or $Port -gt 65515 -or $Port -eq 8501) { throw '1.3 화면은 기존 1.2와 다른 포트를 사용합니다. 기본 포트는 8502입니다.' }
$environmentFile = Join-Path $workspace '공통환경\shared_python.json'
$pythonPath = [string](Get-Content -LiteralPath $environmentFile -Raw -Encoding UTF8 | ConvertFrom-Json).python
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) { throw '기존 공유 Python을 찾지 못했습니다. 공통환경/shared_python.json을 확인해 주세요.' }
$entry = Join-Path $release 'app\streamlit_app.py'
$bindingPath = Join-Path $release 'config\model_binding.json'
if (-not (Test-Path -LiteralPath $entry -PathType Leaf)) { throw '1.3 화면 코드를 찾지 못했습니다.' }
$binding = Get-Content -LiteralPath $bindingPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($binding.schema_version -ne 1 -or $binding.app_version -ne '1.3.0' -or $binding.training_code_version -ne '1.2.0') { throw '1.3 화면과 고정 1.2 모델의 연결 계약이 다릅니다.' }
if ([System.IO.Path]::IsPathRooted([string]$binding.model_run_dir)) { throw '모델 연결은 개인 프로젝트 루트의 상대 경로여야 합니다.' }
$modelRun = [System.IO.Path]::GetFullPath((Join-Path $workspace ([string]$binding.model_run_dir)))
$manifestPath = Join-Path $modelRun 'manifest.json'
if ((Get-LocalSha256 -LiteralPath $manifestPath) -ne $binding.manifest_sha256) { throw '고정 모델 실행 기록의 해시가 다릅니다.' }
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$checkpoint = Join-Path $modelRun ([string]$manifest.selected_checkpoint)
if ((Get-LocalSha256 -LiteralPath $checkpoint) -ne $binding.checkpoint_sha256) { throw '고정 가중치의 해시가 다릅니다.' }
$chosenPort = $Port
while ($chosenPort -lt $Port + 20) {
    if ($chosenPort -eq 8501) { $chosenPort++; continue }
    $probe = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $chosenPort)
    try { $probe.Start(); $probe.Stop(); break }
    catch { $probe.Stop(); $chosenPort++ }
}
if ($chosenPort -ge $Port + 20) { throw '1.3 화면에 사용할 빈 로컬 포트를 찾지 못했습니다.' }
$launchId = 'launch_1_3_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ_') + [Guid]::NewGuid().ToString('N').Substring(0,8)
$logDir = Join-Path $release ('outputs\' + $launchId)
New-Item -ItemType Directory -Path $logDir | Out-Null
$argumentText = '-B -X utf8 -m streamlit run "' + $entry + '" --server.address 127.0.0.1 --server.port ' + $chosenPort + ' --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false'
$process = Start-Process -FilePath $pythonPath -ArgumentList $argumentText -WorkingDirectory $release -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDir 'server.log') -RedirectStandardError (Join-Path $logDir 'server.err.log') -PassThru
$url = 'http://127.0.0.1:' + $chosenPort
$ready = $false
for ($attempt = 0; $attempt -lt 40; $attempt++) {
    $process.Refresh()
    if ($process.HasExited) { break }
    try {
        $response = Invoke-WebRequest -Uri ($url + '/_stcore/health') -UseBasicParsing -TimeoutSec 1
        if ($response.StatusCode -eq 200) { $ready = $true; break }
    }
    catch { Start-Sleep -Milliseconds 500 }
}
$record = @{
    app_version='1.3.0'; model_training_code_version='1.2.0'; code_root=$release;
    workspace=$workspace; url=$url; process_id=$process.Id; owner_process_id=$PID;
    python=$pythonPath; launch_id=$launchId; health_ready=$ready;
    started_utc=[DateTime]::UtcNow.ToString('o'); model_run_id=$binding.run_id;
    model_checkpoint_sha256=$binding.checkpoint_sha256;
    binding_config_sha256=(Get-LocalSha256 -LiteralPath $bindingPath);
    existing_1_2_server_reused=$false; root_launcher_switched=$false
}
$record | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logDir 'launch.json') -Encoding UTF8
if (-not $ready) { throw ('1.3 화면의 응답을 확인하지 못했습니다. 이 실행이 만든 PID: ' + $process.Id + ', 로그: ' + $logDir) }
Write-Output ('VT Review Desk 1.3: ' + $url)
Write-Output ('소유 PID: ' + $process.Id)
Write-Output ('실행 기록: ' + $logDir)
if ($OpenBrowser -and -not $NoBrowser) { Start-Process $url }
