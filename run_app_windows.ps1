<#
.SYNOPSIS
  SmartTicket-NLP - launch the Streamlit application on Windows using the root .venv.

.DESCRIPTION
  Verifies the .venv, the Python dependencies and the trained model artifacts, then starts
  Application\app.py. The app predicts the Queue and Priority of a ticket (Subject + Description)
  with the saved, cross-validation-selected models. Nothing is trained at prediction time.

.PARAMETER Port  Local port (default 8501).
.PARAMETER NoBrowser  Do not open the browser automatically.

.NOTES
  Exit codes: 0 = app ended normally, 1 = .venv missing, 2 = dependency check failed, 3 = model artifacts missing.
#>
[CmdletBinding()]
param([int]$Port = 8501, [switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'
function Say([string]$tag, [string]$msg) { Write-Host ("[{0}] {1}" -f $tag, $msg) }

if (-not (Test-Path $VenvPy)) { Say 'FAIL' '.venv not found. Run .\setup_windows.ps1 first.'; exit 1 }

$artifacts = @(
    'Models\Model_Two\best_queue_linear_svc.joblib',
    'Models\Model_One\artifacts\best_priority_logistic_regression.joblib',
    'Models\Model_Comparison\cv_selection.json',
    'Data\Processed\test_Hadeel_model_ready.csv')
$missing = $artifacts | Where-Object { -not (Test-Path (Join-Path $Root $_)) }
if ($missing) { Say 'FAIL' ("Missing model artifacts: " + ($missing -join ', ') + ". Run .\run_pipeline_windows.ps1 to regenerate them."); exit 3 }
Say 'PASS' 'Model artifacts found'

$prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
& $VenvPy -c "import streamlit, sklearn, spacy, joblib, pandas; spacy.load('en_core_web_sm')" 2>&1 | ForEach-Object { "$_" } | Out-Host
$depCode = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($depCode -ne 0) { Say 'FAIL' 'Dependency check failed. Run .\setup_windows.ps1 (or python validate_environment.py).'; exit 2 }
Say 'PASS' 'Dependencies OK'

Say 'INFO' "Starting Streamlit. Open  http://localhost:$Port  - press Ctrl+C in this window to stop."
$stArgs = @('-m', 'streamlit', 'run', (Join-Path $Root 'Application\app.py'),
          '--server.port', "$Port", '--browser.gatherUsageStats', 'false')
if ($NoBrowser) { $stArgs += @('--server.headless', 'true') }
& $VenvPy @stArgs
exit $LASTEXITCODE
