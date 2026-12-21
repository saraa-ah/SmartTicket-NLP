# SmartTicket-NLP
## Smart Ticket Routing and Classification System

University NLP project that predicts the **queue** (department, 10 classes) and the **priority** (low / medium / high) of a customer-support ticket from its **subject** and **description**. The repository contains the complete, reproducible pipeline (preprocessing, EDA, feature engineering, four models, evaluation), the saved models and reports, a test suite, and a Streamlit application. It is an academic project, not a production system.

**Team:** Hadeel (team leader), Sara, Remas, Safa, Raneem. Contribution details: [`Reports/Team_Contribution_Verification.md`](Reports/Team_Contribution_Verification.md).

## 1. Results at a glance

| Target | Selected model (by cross-validation) | Test macro-F1 | Test accuracy |
|---|---|---:|---:|
| Queue | Linear SVM | 0.3538 | 0.3938 |
| Priority | Logistic Regression | 0.4331 | 0.4513 |

Scores are modest by design of the data: classes overlap, the queue imbalance is 21.27:1, and 143 groups of near-identical tickets carry conflicting labels. Models were selected on cross-validation only; the test set was scored once. See `Deliverables/SmartTicket-NLP-Project-Documentation.docx` for the full report.

## 2. Dataset

The project uses the Kaggle dataset **Customer IT Support - Ticket Dataset** by Tobias Bueck (original file `aa_dataset-tickets-multi-lang-5-2-50-version.csv`, 28,587 rows, 16 columns), stored unchanged as `Data/rowdata.csv`.

- **Dataset URL recorded by the team:** https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets
- **Status: requires confirmation.** The URL appears only in the original README. The Kaggle page could not be opened while this documentation was prepared, and the project's own language-filtering report says that the URL and licence are not recorded in repository metadata. Please open the page, confirm the URL and note the licence shown there before submission. This README makes no licence claim.
- The original annotation guidelines are not available, so the supplied labels are preserved as they are.

### Dataset Dimensions

| Dataset Stage / Artifact | Records | Columns | Notes |
|---|---:|---:|---|
| Original raw dataset (`Data/rowdata.csv`) | 28,587 | 16 | Raw multilingual tickets |
| English candidate dataset (`Data/Processed/english_candidates_Sara.csv`) | 19,371 | 23 | 16 original + 7 traceability and language-detection columns |
| Training set (`Data/Processed/train_Hadeel_english_corrected.csv.gz`) | 15,497 | 31 | 80.00% group-aware split; German text corrected |
| Test set before manual exclusion (`Rerun_Results/Data/Processed/test_Hadeel_english_corrected.csv`) | 3,874 | 31 | 20.00% group-aware split; German text corrected |
| Manually excluded test record (`source_row_id = 9697`) | 1 | — | Approved manual exception after pair review |
| Final test set (`Data/Processed/test_Hadeel_model_ready.csv`) | 3,873 | 31 | Held-out evaluation set after manual exclusion |
| Final records used for modeling (Train + Final Test) | 19,370 | 31 | 15,497 training + 3,873 final test records |

### Original vs. Preprocessing-Generated Columns

- **Original dataset columns (16):** `subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, `tag_1`, `tag_2`, `tag_3`, `tag_4`, `tag_5`, `tag_6`, `tag_7`, `tag_8`.
- **Stage 1 — Language Filtering (+7 columns → 23 total):** `source_row_id`, `predicted_language`, `detection_confidence`, `english_confidence`, `language_filter_category`, `filter_reason`, `detection_evidence`.
- **Stage 3 — Text Cleaning (+3 columns → 26 total):** `cleaned_subject`, `cleaned_body`, `cleaned_text`.
- **Stage 4 — Dataset Preparation & NLP Processing (+5 columns → 31 total):** `tokens`, `lemmatized_text`, `processed_text`, `group_id`, `label_conflict_group`.

Post-resolution and audit-only columns (such as `answer`, `type`, `tag_1`–`tag_8`, `language`, `version`, identifiers, and grouping/conflict metadata) are excluded from model features.

### Dataset Preparation and Holdout Test Set Usage

The preprocessing portion of the overall project workflow runs seven sequential stages:

1. Language detection and English-language filtering using Lingua.
2. Duplicate and missing-value inspection and handling.
3. Text cleaning.
4. spaCy tokenization/lemmatization, near-duplicate grouping, and group-aware stratified 80/20 train/test splitting.
5. Reviewed German-to-English text correction.
6. Approved manual exclusion of one test record (`source_row_id = 9697`).
7. Final read-only preprocessing validation.

One test record (`source_row_id = 9697`) was manually excluded following review and approval ([`Reports/Preprocessing/Manual_Test_Exclusion_9697.md`](Reports/Preprocessing/Manual_Test_Exclusion_9697.md)). This was an explicitly documented manual exception rather than an automatic duplicate-removal rule or a change to the frozen Stage 4 grouping thresholds.

The held-out test set was excluded from:

- Classifier training.
- Feature transformation fitting (TF-IDF vectorization, numerical scaling, and Chi-square feature selection).
- Hyperparameter selection.
- Cross-validation-based model selection.

To maintain methodological transparency, the held-out test set was not completely untouched across every non-modeling stage. Documented activities involving the test set include: reviewed dictionary-based German text correction (60 test tickets updated alongside 240 training tickets), descriptive EDA summaries of label distributions and conflict counts (whereas text-length, vocabulary, and frequent-word analyses used training data only), cross-split similarity validation, transform-only application of training-fitted feature pipelines, and the approved manual exclusion of `source_row_id = 9697`. These documented preprocessing, audit, and transform-only steps are distinct from direct classifier training or hyperparameter-selection leakage. Final test scoring was executed only after cross-validation-based model selection was frozen in [`Models/Model_Comparison/cv_selection.json`](Models/Model_Comparison/cv_selection.json).


## 3. Quick start (Windows 10/11, PowerShell)

Requires Python 3.13 (64-bit) on the PATH. Nothing needs WSL or Docker. The scripts use a per-process execution-policy bypass only; no permanent policy change is made.

```powershell
cd path\to\SmartTicket-NLP
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1        # creates .venv, installs requirements.txt, validates
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_windows.ps1 # full pipeline (about 15 minutes)
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_app_windows.ps1      # Streamlit app at http://localhost:8501
```

**Verification status:** these scripts were written and reviewed but have **not yet been executed on Windows**; the whole workflow was executed and tested on Linux (Python 3.13.18). If spaCy fails with an "Application Control policy" message on a managed PC, see [`WINDOWS_SETUP.md`](WINDOWS_SETUP.md).

## 4. Quick start (Linux / macOS)

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python validate_environment.py
.venv/bin/python run_unified_pipeline.py        # all stages, with logs in Reports/Execution_Logs/
.venv/bin/python -m pytest -q tests             # 48 tests
.venv/bin/python -m streamlit run Application/app.py
```

The unified pipeline never deletes earlier results: an existing `Rerun_Results/` and replaced reports are moved to `Archive/`. There is exactly one environment (`.venv`) and one dependency file (`requirements.txt`).

## 5. Streamlit application

`Application/app.py` takes a **Subject** and a **Description** and returns the **Predicted Queue** and **Predicted Priority**, with ranked scores and the preprocessing trace. It uses the real saved models selected by cross-validation, the team's own cleaning and spaCy preprocessing code, and the saved TF-IDF vectoriser and scaler; nothing is fitted at prediction time. The Linear SVM has no probabilities, so its scores are labelled "relative score". The original repository did not contain an application; it was added during the final repair.

## 6. Workflow

1. Raw dataset. 2. Language filtering (Sara). 3. Duplicates and missing values (Remas). 4. Text cleaning (Safa). 5. spaCy dataset preparation, near-duplicate groups and group-aware 80/20 split (Hadeel). 6. German-term correction and one approved manual test-ticket exclusion (Hadeel). 7. Preprocessing validation (Hadeel). 8. EDA (Raneem). 9. Feature engineering tasks 1-5 (Hadeel, Sara, Remas, Raneem, Safa). 10. Four models with shared group-aware 3-fold CV (Sara: Logistic Regression, Hadeel: Linear SVM, Remas: Multinomial Naive Bayes, Safa: Random Forest). 11. CV comparison and held-out evaluation (Raneem). Details: [`METHODOLOGY.md`](METHODOLOGY.md).

## 7. Documentation map

| File | Content |
|---|---|
| `Deliverables/SmartTicket-NLP-Project-Documentation.docx` | Full academic report |
| `Deliverables/SmartTicket-NLP-Project-Presentation.pptx`, `Presentation-Speaker-Guide.docx` | 20-minute talk (5 speakers) |
| `PROJECT_STRUCTURE.md`, `METHODOLOGY.md` | Layout and methods |
| `WINDOWS_SETUP.md` | Windows installation and troubleshooting |
| `EXECUTION_AND_VALIDATION_REPORT.md`, `TESTING_REPORT.md` | What was run and verified, and how |
| `Reports/Preservation_Audit.md`, `Reports/Team_Contribution_Verification.md`, `CHANGELOG.md` | Preservation, contributions, changes |
| `Reports/Auto/` | Reports generated by Python from the actual result files |

## 8. Known limitations and open items

- Windows execution of the PowerShell scripts is unverified; the spaCy Application Control block on a policy-restricted PC could not be reproduced here and is not bypassed.
- Dataset URL and licence need confirmation (section 2).
- The German-correction mapping was self-derived (an earlier 233-ticket list was unavailable) and should be reviewed.
- An archived report lists 145 conflict groups, the current reports 143; not reconciled.
- Two test tickets have lexical cosine similarity of at least 0.90 to a training ticket (documented validation warning).
- Logistic Regression results differ slightly from the first team run when regenerated (iterative solver); regenerated values are the current ones and the originals are archived.

## 9. Git history

The `.git` repository (branches Hadeel, Raneem-hlial, Remas12, safa, saraa) is unchanged. Because of a 499 MiB per-file delivery limit it is shipped as a second archive, `SmartTicket-NLP-git-history.zip`, next to `SmartTicket-NLP-Final.zip`. To restore it, extract that archive and copy the `.git` folder into the project root.

The superseded trial run `Archive/Rerun_Results_before_full_run_20261221_175512/` (an intermediate rerun whose results are fully superseded by `Rerun_Results/`) is also delivered separately as `SmartTicket-NLP-superseded-trial-run.zip` because of the 400 MiB upload limit. To restore it, extract the archive into the project root (it contains the path `SmartTicket-NLP-Fixed/Archive/...`; copy the `Archive` content into place). The team's original rerun results are inside the main ZIP at `Archive/Rerun_Results_before_full_run_20261221_174554/`.
