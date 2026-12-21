# Windows 10/11 Setup (native PowerShell, no WSL / Docker)

> **Verification status.** The three PowerShell scripts were written for Windows PowerShell 5.1 and PowerShell 7, but **could not be executed on Windows in the environment where the project was repaired** (Linux only). Everything they call (`validate_environment.py`, `run_unified_pipeline.py`, pytest, Streamlit) was executed on Linux with the exact pinned package versions. **Windows compatibility is therefore unverified until someone runs the three commands below on a Windows machine.** Please report any failure together with the log under `Reports\Execution_Logs\`.

## 1. Prerequisites
* Windows 10/11, PowerShell 5.1 (built in) or 7+.
* Python **3.13.x** from python.org (tick *Add python.exe to PATH*). 3.11/3.12 are accepted with a warning but untested.
* About 3 GB free disk space and an internet connection for the first `pip install` (spaCy model wheel comes from GitHub).

## 2. Commands (run from the project root, e.g. in the VS Code terminal)
```powershell
# one-time setup (creates .venv, installs requirements.txt, validates)
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1

# full pipeline (archives old results, never deletes), then the pytest suite
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_windows.ps1

# Streamlit application  -> http://localhost:8501
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_app_windows.ps1
```
`-ExecutionPolicy Bypass` applies to that single process only; the machine or user policy is not changed. If your policy already allows local scripts you may run `.\setup_windows.ps1` directly.

All scripts are safe to re-run. `setup_windows.ps1` keeps an existing `.venv`; use `-Recreate` only if you want a fresh one. Exit codes are documented in each script header.

## 3. Manual equivalent
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe validate_environment.py
.\.venv\Scripts\python.exe run_unified_pipeline.py
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m streamlit run Application\app.py
```
Set `$env:PYTHONUTF8 = "1"` when running individual team scripts by hand (several write UTF-8 reports without an explicit encoding; the runners and `.ps1` scripts set it for you).

## 4. Application Control (`DLL load failed while importing arc_eager`)
**Reported symptom:** `DLL load failed while importing arc_eager: An Application Control policy has blocked this file.`

**What the evidence says.** `arc_eager` is a compiled extension (`.pyd`) shipped inside the official spaCy wheel (`spacy/pipeline/_parser_internals/arc_eager*.pyd`). The message text is produced by Windows (Windows Defender Application Control / Smart App Control / AppLocker, error 4551) when the policy refuses to load an unsigned or untrusted binary. It is **not** produced by a missing dependency, a version conflict or a broken virtual environment (those give `ModuleNotFoundError` or a different DLL error). On Linux the identical spaCy 3.8.18 wheel imports `arc_eager` without problems (verified; see `Reports/Execution_Logs/environment_validation.json`). The block is therefore machine-policy specific.

**What was and was not done.**
* The policy was not disabled or bypassed, and no DLL was downloaded or replaced.
* `validate_environment.py` now distinguishes *installed-but-blocked* from *missing* and prints the exact error text as evidence.
* **Not verified on Windows**: the block itself could not be reproduced or lifted here.

**Administrator-approved resolutions** (choose with your IT department):
1. Ask the administrator to allow the project's `.venv\Lib\site-packages` binaries (path rule, or the publisher/hash of the spaCy, thinc, cymem, preshed, murmurhash and blis wheels) in the WDAC/AppLocker policy.
2. Use a university/lab machine or a managed environment on which Python compiled extensions are permitted.
3. Smart App Control (consumer Windows 11) cannot be set per-app; it can only be turned off by the owner of the PC - do this only on a personal device and only if you accept the security trade-off.

**There is no behaviour-preserving fallback.** The saved models expect the exact `processed_text` produced by spaCy `en_core_web_sm` with the project's protected-term and lemma-pin configuration. Replacing spaCy with another tokenizer would change the model inputs. The Streamlit app likewise needs spaCy to preprocess a new ticket.
