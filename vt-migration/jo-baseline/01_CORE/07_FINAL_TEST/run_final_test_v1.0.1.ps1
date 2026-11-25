#requires -Version 5.1
param(
  [Parameter(Mandatory=$true)]
  [ValidateSet('Prepare','Preprocess','Evaluate')]
  [string] $Stage,
  [string] $DatasetRoot = '',
  [string] $Downloads = "$env:USERPROFILE\Downloads"
)
$ErrorActionPreference = 'Stop'
$package = Split-Path -Parent $MyInvocation.MyCommand.Path
$main = Join-Path $package '01_코드\vtac_final_test_v1.0.0.py'
$refs = Join-Path $package '01_코드\동결참조코드'
$config = Join-Path $package '02_설정'
$events = Join-Path $Downloads 'vtac_audit_output\vtac_events.csv'
$release = Join-Path $Downloads 'vtac_test_release_locked_v1.0.0'
$releaseScript = Join-Path $release 'vtac_preprocess_v1.0.2_TEST_RELEASE.py'
$testRoot = Join-Path $Downloads 'vtac_test_preprocess_output'
$testRun = Join-Path $testRoot 'test_20261122_frozen_v1_0_0'
$train = Join-Path $Downloads 'vtac_preprocess_output\run_20261117T015638Z_74e8607a'
$val = Join-Path $Downloads 'vtac_preprocess_output\run_20261117T022516Z_ebc0c005'
$cal = Join-Path $Downloads 'vtac_b2_policy_output\calibration_seed2026_v0.1.0'
$out = Join-Path $Downloads 'vtac_final_test_result_v1.0.0'

function Require-Path([string] $Path) {
  if (-not (Test-Path -LiteralPath $Path)) { throw "필수 경로 없음: $Path" }
}
function Run-Python([string[]] $Arguments) {
  & python @Arguments
  if ($LASTEXITCODE -ne 0) { throw "Python 실패 (exit code=$LASTEXITCODE). Test 결과를 보고 임계값을 바꾸거나 재학습하지 마세요." }
}
Require-Path $main
Require-Path $events

if ($Stage -eq 'Prepare') {
  if (Test-Path -LiteralPath $release) { throw "동결 출력 폴더가 이미 존재합니다: $release" }
  $argv = @($main,'prepare',
    '--original-preprocess',(Join-Path $config 'vtac_preprocess_v1.0.2_원본.py'),
    '--patch',(Join-Path $config '전처리_v1.0.2_Test허용_2줄변경_승인_v1.0.0.diff'),
    '--freeze-manifest',(Join-Path $config 'freeze_candidate_manifest.json'),
    '--freeze-summary',(Join-Path $config 'freeze_preflight_summary.json'),
    '--official-events',$events,
    '--out',$release)
  Run-Python $argv
  Write-Host "[OK] 동결본 생성. Test 파형 미사용. 다음: -Stage Preprocess" -ForegroundColor Green
  exit 0
}

Require-Path (Join-Path $release 'test_release_lock.json')
Require-Path $releaseScript
$actual = (Get-FileHash -LiteralPath $releaseScript -Algorithm SHA256).Hash.ToLowerInvariant()
$expected = '7e956210cf31bea9b0d9abefbf6ad5352c65f97e21648e56740e80a94bc091d9'
if ($actual -ne $expected) { throw "Test release SHA256 불일치: $actual" }

if ($Stage -eq 'Preprocess') {
  if (-not $DatasetRoot) {
    $candidate = @(Get-ChildItem -LiteralPath $Downloads -Directory | Where-Object {
      Test-Path -LiteralPath (Join-Path $_.FullName 'annotated_waveforms')
    })
    if ($candidate.Count -ne 1) {
      throw "데이터셋 루트 자동 탐색 후보 $($candidate.Count)개. '-DatasetRoot ""D:\경로\VTaC""' 를 명시하세요. annotated_waveforms 상위 폴더입니다."
    }
    $DatasetRoot = $candidate[0].FullName
  }
  Require-Path (Join-Path $DatasetRoot 'annotated_waveforms')
  if (Test-Path -LiteralPath $testRun) { throw "Test 전처리 이미 실행됨: $testRun. 동일 Test 반복 실행 금지." }
  $argv = @($releaseScript,'--root',$DatasetRoot,'--events',$events,'--out',$testRoot,
            '--split','test','--limit','0','--run-id','test_20261122_frozen_v1_0_0')
  Run-Python $argv
  Write-Host "[OK] Test 전처리 산출됨. summary.json에서 error=0 확인 후 -Stage Evaluate" -ForegroundColor Green
  exit 0
}

if ($Stage -eq 'Evaluate') {
  foreach ($path in @($testRun,$train,$val,$cal)) { Require-Path $path }
  if (Test-Path -LiteralPath $out) { throw "Test 평가 산출물 이미 존재: $out. 다시 실행하지 마세요." }
  $argv = @($main,'evaluate',
    '--release-dir',$release,
    '--test-run',$testRun,'--train-run',$train,'--val-run',$val,
    '--calibration-run',$cal,'--official-events',$events,
    '--b0-script',(Join-Path $refs 'vtac_b0_v1.0.0.py'),
    '--b1-script',(Join-Path $refs 'vtac_b1_v1.0.0.py'),
    '--b2-script',(Join-Path $refs 'vtac_b2_channel_ablation_v0.1.0.py'),
    '--policy-script',(Join-Path $refs 'vtac_b2_review_policy_v0.1.0.py'),
    '--consistent-script',(Join-Path $refs 'vtac_b2_consistent_eval_v0.1.0.py'),
    '--out',$out,'--device','cpu','--batch-size','32')
  Run-Python $argv
  Write-Host "[OK] 동결된 단일 Test 평가 완료. 출력: $out" -ForegroundColor Green
  exit 0
}
