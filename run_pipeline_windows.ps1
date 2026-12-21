<#
.SYNOPSIS
  SmartTicket-NLP - run the complete pipeline natively on Windows using the root .venv.

.DESCRIPTION
  Validates the environment, then runs run_unified_pipeline.py:
    preprocessing -> EDA -> feature engineering -> CV splits -> model training -> model comparison ->
    final evaluation -> inference export -> automatic reports -> output validation
  and finally the pytest suite. Previous results are ARCHIVED (moved into Archive\), never deleted.
  Execution logs are written to Reports\Execution_Logs\.

  Expected run time on a laptop: roughly 15-40 minutes (spaCy + similarity grouping + model search).

.PARAMETER SkipTests   Do not run pytest after the pipeline.

.NOTES
  Exit codes: 0 = PASS, 1 = .venv missing, 2 = environment validation failed, 3 = pipeline failed, 4 = tests failed.
  Use "powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_windows.ps1" if script execution is restricted
  (affects this process only).
#>
[CmdletBinding()]
param([switch]$SkipTests)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'
$LogDir = Join-Path $Root 'Reports\Execution_Logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'

function Say([string]$tag, [string]$msg) { Write-Host ("[{0}] {1}" -f $tag, $msg) }

function Run-Native([string]$exe, [string[]]$arguments, [string]$log) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $exe @arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append | Out-Host
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return $code
}

if (-not (Test-Path $VenvPy)) { Say 'FAIL' '.venv not found. Run .\setup_windows.ps1 first.'; exit 1 }

Say 'INFO' 'Step 1/3 - environment validation'
if ((Run-Native $VenvPy @((Join-Path $Root 'validate_environment.py')) (Join-Path $LogDir "env_validation_run_$Stamp.log")) -ne 0) {
    Say 'FAIL' 'Environment validation failed - pipeline not started.'; exit 2
}

Say 'INFO' 'Step 2/3 - unified pipeline (this takes a while; progress is streamed below)'
$pipeLog = Join-Path $LogDir "pipeline_console_$Stamp.log"
$code = Run-Native $VenvPy @('-u', (Join-Path $Root 'run_unified_pipeline.py')) $pipeLog
if ($code -ne 0) { Say 'FAIL' "Pipeline failed (exit $code). See $pipeLog and the unified_pipeline_*.log files."; exit 3 }
Say 'PASS' 'Pipeline completed'

if (-not $SkipTests) {
    Say 'INFO' 'Step 3/3 - pytest suite'
    $testLog = Join-Path $LogDir "pytest_$Stamp.log"
    $code = Run-Native $VenvPy @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', (Join-Path $Root 'tests')) $testLog
    if ($code -ne 0) { Say 'FAIL' "Tests failed. See $testLog"; exit 4 }
    Say 'PASS' 'Tests passed'
}

Say 'PASS' 'ALL DONE. Reports: Reports\Auto\   Evaluation: Evaluation\   Logs: Reports\Execution_Logs\'
exit 0
