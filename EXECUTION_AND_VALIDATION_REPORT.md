# Execution and Validation Report

This report separates what was **inspected**, **executed** and **not verified**.

## 1. Verification levels

| Item | Level | Evidence |
|---|---|---|
| Code inspection of all scripts, contribution verification | Inspected | `Reports/Team_Contribution_Verification.md` |
| Imports and pinned versions (Linux, Python 3.13.18) | Executed | `environment_validation.json` (27 PASS) |
| Unit/integration tests | Executed (Linux) | `pytest_linux_final.log` (48 passed) |
| Full pipeline `run_unified_pipeline.py` | Executed (Linux) | `unified_pipeline_20261221_175512.log/.json` |
| Output validation | Executed (Linux) | `output_validation.json` (33 PASS) |
| Streamlit start-up and real predictions | Executed (Linux) | `streamlit_server_linux.log`, screenshot, AppTest |
| **PowerShell scripts on Windows 10/11** | **NOT executed** | none |
| **spaCy Application Control block** | **Not reproduced**, not bypassed | see `WINDOWS_SETUP.md` |

## 2. Environment

Python 3.13.18 on Linux (2 CPUs, 7 GB RAM). Pins: numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, spaCy 3.8.18 with en_core_web_sm 3.8.0, Lingua 2.2.0, Streamlit 1.68.0, pytest 9.2.0.

## 3. Unified pipeline run

Run id 20261221_175512, final status **PASS**.

| Stage | Seconds | Exit | Status |
|---|---:|---:|---|
| 0/7 - Environment validation | 2.0 | 0 | PASS |
| 1/7 - Preprocessing (7 team stages) | 443.2 | 0 | PASS |
| 2/7 - Exploratory Data Analysis | 3.8 | 0 | PASS |
| 3/7 - Feature Engineering (6 team stages) | 79.6 | 0 | PASS |
| 4/7 - CV splits, model training, CV comparison, final evaluation | 279.7 | 0 | PASS |
| 5/7 - Inference artifact export | 4.7 | 0 | PASS |
| 6/7 - Automatic report generation | 4.9 | 0 | PASS |
| 7/7 - Output validation | 2.5 | 0 | PASS |

## 4. Reproduction of the team's results

- Preprocessing outputs: text, labels, ids, groups and splits identical to the original run; only language confidences differ by at most 3e-15.
- Preprocessing validation: 42 PASS, 1 WARNING, 0 FAIL (same as the original).
- Linear SVM, Naive Bayes and Random Forest reproduce exactly. Logistic Regression differs slightly (priority test macro-F1 0.43372 to 0.43311; queue 0.34993 to 0.34663; CV priority 0.42420 to 0.42463; CV queue 0.33380 to 0.33317). Selected models unchanged. Originals are in `Archive/model_pipeline_backups/20261221_180401`.

## 5. Fixes made during the repair

See `CHANGELOG.md`. Main ones: Windows-incompatible guards removed, an import of a non-existent module fixed, CRLF-sensitive hashes made tolerant, UTF-8 child processes, a Streamlit application added, one environment and one requirements file.

## 6. Unresolved

1. Windows run of the three PowerShell scripts.
2. Application Control / spaCy `arc_eager` block on a managed Windows PC: diagnostics and administrator options are documented; no fallback that preserves the methodology exists.
3. Dataset URL and licence confirmation.
4. German-correction mapping review.
5. Conflict groups 145 (archived report) vs 143 (current).
6. Two test tickets with cosine >= 0.90 to training tickets (warning).
