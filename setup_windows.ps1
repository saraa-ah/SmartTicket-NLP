<#
.SYNOPSIS
  SmartTicket-NLP - Windows 10/11 setup (PowerShell 5.1 or 7+, no WSL / Docker needed).

.DESCRIPTION
  1. Finds a supported Python (3.13 preferred, >= 3.11 accepted with a warning).
  2. Creates the single root virtual environment .\.venv (an existing one is preserved).
  3. Installs the root requirements.txt (including the pinned spaCy model wheel).
  4. Runs validate_environment.py (Python, packages, imports, spaCy model, artifacts).
  5. Prints PASS/FAIL and returns an exit code.

  Safe to re-run. It never changes the machine-wide PowerShell execution policy and never tries to
  bypass Windows Application Control / WDAC policies.

  If scripts are blocked on your machine, start it for this one process only:
    powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1

.PARAMETER Recreate   Delete and recreate .venv (only if you explicitly ask for it).
.PARAMETER SkipValidation  Skip validate_environment.py.

.NOTES
  Exit codes: 0 = PASS, 1 = no suitable Python, 2 = venv creation failed,
              3 = dependency installation failed, 4 = environment validation failed.
#>
[CmdletBinding()]
param([switch]$Recreate, [switch]$SkipValidation)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'

$LogDir = Join-Path $Root 'Reports\Execution_Logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("setup_windows_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))

function Say([string]$tag, [string]$msg) {
    $line = "[{0}] {1}" -f $tag, $msg
    Write-Host $line
    Add-Content -Path $Log -Value $line -Encoding UTF8
}

function Run-Native([string]$exe, [string[]]$arguments) {
    # Runs a native command, mirrors its output to the log, returns the exit code.
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $exe @arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return $code
}

function Get-PyVersion([string]$exe, [string[]]$pre) {
    try {
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $out = & $exe @pre -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>$null
        $ErrorActionPreference = $prev
        if ($LASTEXITCODE -eq 0 -and $out -match '^\d+\.\d+\.\d+$') { return [version]$out }
    } catch { }
    return $null
}

Say 'INFO' "SmartTicket-NLP Windows setup - project root: $Root"
Say 'INFO' "Log file: $Log"

# ---- 1. locate Python ---------------------------------------------------------------------------
$candidates = @(
    @{ Exe = 'py';      Pre = @('-3.13') },
    @{ Exe = 'py';      Pre = @('-3.12') },
    @{ Exe = 'py';      Pre = @('-3.11') },
    @{ Exe = 'python';  Pre = @() },
    @{ Exe = 'python3'; Pre = @() }
)
$py = $null; $pyVer = $null
foreach ($c in $candidates) {
    $v = Get-PyVersion $c.Exe $c.Pre
    if ($v -and $v.Major -eq 3 -and $v.Minor -ge 11) {
        if (-not $pyVer -or ($v.Minor -eq 13 -and $pyVer.Minor -ne 13)) { $py = $c; $pyVer = $v }
        if ($v.Minor -eq 13) { break }
    }
}
if (-not $py) {
    Say 'FAIL' 'No Python >= 3.11 found. Install Python 3.13 from https://www.python.org/downloads/windows/ (tick "Add python.exe to PATH") and re-run.'
    exit 1
}
if ($pyVer.Minor -eq 13) { Say 'PASS' "Python $pyVer (tested family 3.13)" }
else { Say 'WARN' "Python $pyVer found. The pinned stack was validated on 3.13.x; other versions are untested." }

# ---- 2. virtual environment ---------------------------------------------------------------------
$Venv = Join-Path $Root '.venv'
$VenvPy = Join-Path $Venv 'Scripts\python.exe'
if ($Recreate -and (Test-Path $Venv)) {
    Say 'INFO' 'Recreate requested: removing .venv'
    Remove-Item -Recurse -Force $Venv
}
if (Test-Path $VenvPy) {
    $existing = Get-PyVersion $VenvPy @()
    if ($existing) { Say 'PASS' "Existing .venv preserved (Python $existing)" }
    else { Say 'FAIL' '.venv exists but its Python does not start. Re-run with -Recreate.'; exit 2 }
} else {
    Say 'INFO' 'Creating .venv ...'
    $code = Run-Native $py.Exe ($py.Pre + @('-m', 'venv', $Venv))
    if ($code -ne 0 -or -not (Test-Path $VenvPy)) { Say 'FAIL' 'Could not create .venv'; exit 2 }
    Say 'PASS' '.venv created'
}

# ---- 3. dependencies ----------------------------------------------------------------------------
Say 'INFO' 'Installing requirements.txt (first run downloads ~300 MB; later runs are quick) ...'
$code = Run-Native $VenvPy @('-m', 'pip', 'install', '-r', (Join-Path $Root 'requirements.txt'))
if ($code -ne 0) {
    Say 'FAIL' 'pip install failed. Check the log above (network / proxy / disk space).'
    exit 3
}
Say 'PASS' 'Dependencies installed'

# ---- 4. validation ------------------------------------------------------------------------------
if (-not $SkipValidation) {
    Say 'INFO' 'Running validate_environment.py ...'
    $code = Run-Native $VenvPy @((Join-Path $Root 'validate_environment.py'))
    if ($code -ne 0) {
        Say 'FAIL' 'Environment validation reported FAIL. If the text mentions "Application Control" see WINDOWS_SETUP.md (do not bypass the policy).'
        exit 4
    }
    Say 'PASS' 'Environment validation passed'
}

Say 'PASS' 'SETUP COMPLETE.  Next:  .\run_pipeline_windows.ps1   (full pipeline)   or   .\run_app_windows.ps1   (Streamlit app)'
exit 0
