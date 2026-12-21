# Preservation Audit

Comparison of the untouched original (`SmartTicket-NLP.zip`, SHA-256 `d43fc3c7...adc23`, extracted and kept read-only under the backup folder) with the final project folder. File contents were compared by SHA-256 (excluding `.git`, `.venv`, caches).

| Category | Files |
|---|---:|
| Original files (excluding .git) | 241 |
| Preserved byte-identical | 47 |
| Modified or regenerated | 194 |
| Deleted | 0 |
| Renamed | 0 |
| Added | 376 |

**Nothing was deleted or renamed.** The `.git` history (branches Hadeel, Raneem-hlial, Remas12, safa, saraa) is kept unchanged. The original raw dataset `Data/rowdata.csv` is byte-identical (SHA-256 `07f2268c...d485`).

## 1. Source files that were modified (8)

| File | Reason |
|---|---|
| `run_unified_pipeline.py` | Rewritten: cross-platform, archives old output, 8 stages, execution logs |
| `run_preprocessing_pipeline.py`, `run_models_pipeline.py`, `run_feature_engineering_pipeline.py` | Removed Linux/WSL-only guards (`os.name == "posix"`), UTF-8 child environment, removed the temporary alias-file hack in the feature runner |
| `Feature Engineering/05_Feature_Evaluation_Safa.py` | Imports Task 4 by file path (`04_Feature_Integration_Raneem.py`) instead of the non-existent module name `04_Feature_Integration` |
| `Evaluation/evaluate_models.py`, `Models/Model_Comparison/compare_models.py` | CRLF-tolerant SHA-256 hashing and explicit `\n` line endings so results are identical on Windows and Linux |
| `requirements.txt` | One root file; adds `streamlit` and `pytest`; legacy per-model requirement files are superseded |

The scientific logic (cleaning, splitting, features, hyperparameter grids, selection rule, metrics) was not changed.

## 2. Generated outputs that were regenerated (186)

The full pipeline was re-executed. These files are pipeline outputs, not hand-edited files. By top-level folder: Rerun_Results: 70, Models: 42, Features: 42, Reports: 14, Evaluation: 10, EDA: 6, Data: 2.

* The previous `Rerun_Results/` folder was **moved** (not deleted) to `Archive/Rerun_Results_before_full_run_20261221_174554`; the newly generated `Rerun_Results/` takes its place.
* The previous `Models/`, `Evaluation/`, `Features/`, `Data/Processed` and `Reports` outputs are copied to `Archive/model_pipeline_backups/20261221_180401` before being overwritten.
* Result of the comparison: all text, labels, ids, groups and split memberships are identical to the original. Only `detection_confidence` and `english_confidence` differ in the 15th decimal for about 10% of rows. Linear SVM, Naive Bayes and Random Forest models reproduce identically. Logistic Regression differs slightly (priority test macro-F1 0.43372 to 0.43311; queue 0.34993 to 0.34663). The selected models did not change.
* A superseded trial rerun is kept under `Archive/Rerun_Results_before_full_run_20261221_175512`.

## 3. Files added (376)

By top-level folder: Archive: 223, Deliverables: 93, Reports: 38, (root): 9, tests: 7, Application: 4, Rerun_Results: 2.

Main additions: `Application/` (Streamlit app, inference engine, bundle export; the original project contained no application), `tests/` (48 tests), `validate_environment.py`, `validate_outputs.py`, `generate_reports.py`, `setup_windows.ps1`, `run_pipeline_windows.ps1`, `run_app_windows.ps1`, `.gitattributes`, `WINDOWS_SETUP.md`, `CHANGELOG.md`, `Reports/Auto/`, `Reports/Execution_Logs/`, `Reports/Team_Contribution_Verification.md`, `Deliverables/` (documentation, presentation, speaker guide, build scripts), and the archived copies under `Archive/`.

## 4. Relocated

Only the previous `Rerun_Results/` (see section 2). No other file changed location.

## 5. Deleted

None.

## 6. Delivery packaging note

For upload-size reasons the delivery is split into three archives: `SmartTicket-NLP-Final.zip` (project without `.git` and without the superseded trial rerun), `SmartTicket-NLP-git-history.zip` (the unchanged `.git`), and `SmartTicket-NLP-superseded-trial-run.zip` (`Archive/Rerun_Results_before_full_run_20261221_175512`). Nothing was deleted; the three archives together contain everything.
