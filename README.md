# SmartTicket-NLP: Smart Support Ticket Routing and Classification System

A university NLP project that classifies customer-support tickets into the responsible **queue** (department, 10 classes) and a **priority** level (low, medium, high) from the ticket **subject** and **description**. The repository holds the complete pipeline (preprocessing, EDA, feature engineering, four models, evaluation), the saved models and reports, a test suite, Windows and Linux run scripts, and a Streamlit application.

## Table of contents
1. [Problem statement and objectives](#1-problem-statement-and-objectives)
2. [Dataset](#2-dataset)
3. [Technologies](#3-technologies)
4. [Architecture and folder structure](#4-architecture-and-folder-structure)
5. [Pipeline overview](#5-pipeline-overview)
6. [Preprocessing](#6-preprocessing)
7. [Exploratory data analysis](#7-exploratory-data-analysis)
8. [Feature engineering](#8-feature-engineering)
9. [Models](#9-models)
10. [Evaluation and verified results](#10-evaluation-and-verified-results)
11. [Streamlit application](#11-streamlit-application)
12. [Installation](#12-installation)
13. [Running the project](#13-running-the-project)
14. [Testing and validation](#14-testing-and-validation)
15. [Reports and documentation](#15-reports-and-documentation)
16. [Team contributions](#16-team-contributions)
17. [Project summary](#17-project-summary)

## 1. Problem statement and objectives
Support teams receive tickets as free text. Routing each ticket to the right department and judging its urgency by hand is slow and inconsistent. SmartTicket-NLP trains classical machine-learning models to suggest both decisions.

Objectives: (1) build a reproducible text pipeline from raw data to saved models; (2) prevent data leakage (near-duplicate tickets stay on one side of the split; every fitted component uses training data only); (3) compare four model families fairly with shared group-aware cross-validation and select models by cross-validation only; (4) report held-out test results honestly; (5) provide a working application and an environment that runs on Windows and Linux.

## 2. Dataset
The team searched for and selected an existing Kaggle dataset, **Customer IT Support - Ticket Dataset** by Tobias Bueck (original file `aa_dataset-tickets-multi-lang-5-2-50-version.csv`; 28,587 rows, 16 columns), stored unchanged as [`Data/rowdata.csv`](Data/rowdata.csv). The data was not collected by the team.

- **Kaggle source:** [Customer IT Support - Ticket Dataset](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets), published by Tobias Bueck. The team selected this existing dataset; it was not collected by the team.
- The supplied `queue` and `priority` labels are used as the classification targets.

| Stage | Records | Columns |
|---|---:|---:|
| Raw dataset (`Data/rowdata.csv`) | 28,587 | 16 |
| English candidates (`Data/Processed/english_candidates_Sara.csv`) | 19,371 | 23 |
| Training set (`Data/Processed/train_Hadeel_english_corrected.csv.gz`) | 15,497 | 31 |
| Test set before manual exclusion | 3,874 | 31 |
| Final test set (`Data/Processed/test_Hadeel_model_ready.csv`) | 3,873 | 31 |
| Modelling data (train + final test) | 19,370 | 31 |

The dataset has different class frequencies across both targets (queue imbalance ratio 21.27:1; priority 1.96:1). Near-duplicate analysis identified 143 groups containing 1,188 tickets. These groups were kept intact during splitting to support leakage-aware evaluation, and the supplied labels were preserved.

## 3. Technologies
Python 3.13, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, spaCy 3.8.18 (`en_core_web_sm` 3.8.0), Lingua 2.2.0, matplotlib 3.11.2, Streamlit 1.68.0, pytest 9.2.0 (exact pins in [`requirements.txt`](requirements.txt)). The root `requirements.txt` is the canonical dependency file for the project environment. Use the single project-level `.venv` for the documented workflows.

## 4. Architecture and folder structure
```text
SmartTicket-NLP/
├── Data/                     raw data (rowdata.csv) and model-ready train/test (Processed/)
├── Preprocessing/            7 team scripts, one per preprocessing stage
├── EDA/                      EDA_Raneem.py and figures (Figures_Raneem/)
├── Feature Engineering/      tasks 01-05, 04_Imbalance_Validation.py, feature_transformers.py
├── Features/                 saved vectorisers, scalers, sparse matrices, experiment results
├── Models/                   Model_One (LR), Model_Two (SVM), Model_Three (NB), Random_Forest,
│                             Shared (CV splits), Model_Comparison
├── Evaluation/               evaluate_models.py, test metrics, confusion matrices, manifest
├── Application/              app.py, inference.py, export_inference_bundle.py, inference_manifest.json
├── tests/                    pytest suite (48 tests)
├── Reports/                  stage reports, Auto/ (generated), Execution_Logs/
├── Rerun_Results/            outputs of the latest preprocessing/EDA/feature run (regenerable)
├── Archive/                  historical files; replaced results are moved here, never deleted
├── run_unified_pipeline.py   whole pipeline (8 stages)
├── run_preprocessing_pipeline.py, run_feature_engineering_pipeline.py, run_models_pipeline.py
├── validate_environment.py, validate_outputs.py, generate_reports.py
├── setup_windows.ps1, run_pipeline_windows.ps1, run_app_windows.ps1
└── requirements.txt, WINDOWS_SETUP.md, PROJECT_STRUCTURE.md, METHODOLOGY.md, TESTING_REPORT.md, ...
```

## 5. Pipeline overview
Execution order of [`run_unified_pipeline.py`](run_unified_pipeline.py):

| # | Stage | Script |
|---|---|---|
| 0 | Environment validation | `validate_environment.py` |
| 1 | Preprocessing (7 team stages) | `run_preprocessing_pipeline.py` |
| 2 | EDA | `EDA/EDA_Raneem.py` |
| 3 | Feature engineering (tasks 1-5) | `run_feature_engineering_pipeline.py` |
| 4 | CV splits, four models, CV comparison, held-out evaluation | `run_models_pipeline.py` |
| 5 | Inference manifest and parity self-test | `Application/export_inference_bundle.py` |
| 6 | Automatic reports | `generate_reports.py` |
| 7 | Output validation | `validate_outputs.py` |

An existing `Rerun_Results/` is moved to `Archive/` before a full run; nothing is deleted. Logs and JSON metadata go to `Reports/Execution_Logs/`.

## 6. Preprocessing
Run order in the code (`run_preprocessing_pipeline.py`):
1. **Language filtering** (Sara, `Preprocessing/language_filtering_sara.py`): Lingua detection; 19,371 English candidates, 8,883 non-English and 333 uncertain tickets excluded.
2. **Duplicates and missing values** (Remas, `Duplicates_Missing_Remas.py`): exact-duplicate check (none found), missing/blank value standardisation.
3. **Text cleaning** (Safa, `Text_Cleaning_Safa.py`): lower-casing, markup/URL/e-mail removal, whitespace normalisation; anonymisation placeholders kept. No tokenisation here.
4. **Dataset preparation** (Hadeel, `Dataset_Preparation_Hadeel.py`): spaCy tokenisation, lemmatisation, stop-word handling with protected terms, near-duplicate grouping, group-aware stratified 80/20 split.
5. **German text correction** (Hadeel, `German_Text_Correction_Hadeel.py`): reviewed token-exact dictionary; 300 tickets changed (240 train, 60 test); labels unchanged.
6. **Manual exclusion** (Hadeel, `Exclude_Manual_Test_Ticket.py`): removes test ticket `source_row_id` 9697, a near-paraphrase of training ticket 8557 (documented in `Reports/Preprocessing/Manual_Test_Exclusion_9697.md`).
7. **Validation** (Hadeel, `Validate_Preprocessing_Hadeel.py`): final checks cover schema, dimensions, identifiers, labels, derived-column alignment, and train/test separation.

## 7. Exploratory data analysis
`EDA/EDA_Raneem.py` (Raneem) produces queue and priority distributions, queue-by-priority view, text-length comparison, vocabulary and frequent-word analyses in `EDA/Figures_Raneem/`. Median ticket length falls from 59.0 to 40.0 tokens and vocabulary from 9,971 to 3,691 types (training set).

## 8. Feature engineering
| Task | Content | Owner | Script |
|---|---|---|---|
| 1 | TF-IDF unigram and bigram vectorisation, fitted on train only | Hadeel | `01_TFIDF_Vectorization_Hadeel.py` |
| 2 | N-gram and chi-square feature selection study | Sara | `02_Ngrams_Feature_Selection_Sara.py` |
| 3 | Five numerical features (`word_count`, `char_count`, `subject_length`, `body_length`, `has_subject`) | Remas | `03_Additional_Feature_Engineering_Remas.py` |
| 4 | Feature integration, scaling, imbalance validation | Raneem | `04_Feature_Integration_Raneem.py`, `04_Imbalance_Validation.py` |
| 5 | Feature evaluation (experiments A-I) | Safa | `05_Feature_Evaluation_Safa.py` |
| - | Shared feature transformers | Hadeel | `feature_transformers.py` |

Selected: queue = TF-IDF 1-2 grams (47,712 features); priority = same plus the five numeric features (47,717 features).

## 9. Models
For each target, all four model families are compared using the same target-specific feature matrix and the same saved 3-fold `StratifiedGroupKFold` splits (`Models/Shared/`). Class-balanced weighting is applied where supported, and model selection uses cross-validation on the training data.

| Model | Owner | Folder |
|---|---|---|
| Logistic Regression | Sara | `Models/Model_One/` |
| Linear SVM | Hadeel | `Models/Model_Two/` |
| Multinomial Naive Bayes | Remas | `Models/Model_Three/` |
| Random Forest | Safa | `Models/Random_Forest/` |
| Comparison and selection | Raneem | `Models/Model_Comparison/` |

## 10. Evaluation and verified results
Models are selected by mean cross-validation macro-F1 on training data (`Models/Model_Comparison/cv_selection.json`), then scored once on the held-out test set (3,873 tickets). Values below come from `Models/Model_Comparison/cv_comparison.csv` and `Evaluation/test_comparison.csv` of the Windows 11 run (Python 3.13.15).

**Queue** (selected by CV: Linear SVM)

| Model | CV macro-F1 | Test macro-F1 | Test accuracy | Test weighted-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.3341 | 0.3475 | 0.3940 | 0.3923 |
| Linear SVM | 0.3356 | 0.3539 | 0.3940 | 0.3932 |
| Multinomial Naive Bayes | 0.3074 | 0.3282 | 0.3834 | 0.3837 |
| Random Forest | 0.3250 | 0.3472 | 0.4185 | 0.4019 |

**Priority** (selected by CV: Logistic Regression)

| Model | CV macro-F1 | Test macro-F1 | Test accuracy | Test weighted-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.4247 | 0.4324 | 0.4506 | 0.4536 |
| Linear SVM | 0.4204 | 0.4264 | 0.4557 | 0.4532 |
| Multinomial Naive Bayes | 0.4217 | 0.4208 | 0.4451 | 0.4437 |
| Random Forest | 0.4177 | 0.4300 | 0.4725 | 0.4610 |

Selected models on the held-out test set: queue **0.3539** macro-F1 (accuracy 0.3940); priority **0.4324** macro-F1 (accuracy 0.4506). Macro-F1 was used as the primary selection metric to account for class imbalance, while accuracy and weighted-F1 provide complementary views of performance. Confusion matrices: `Evaluation/queue_confusion_matrix.png`, `Evaluation/priority_confusion_matrix.png`.

## 11. Streamlit application
`Application/app.py` takes a **Ticket Subject** and **Ticket Description** and shows the **Predicted Queue** and **Predicted Priority** with the model name and top score, expandable ranked scores and the preprocessing applied, a button that loads a random real test ticket, and a sidebar with model information. It uses the real saved models frozen by cross-validation, the team's own cleaning and spaCy code, and the saved TF-IDF vectoriser and scaler. Nothing is fitted at prediction time. Linear SVM has no probabilities, so its numbers are relative scores. It is intended for English tickets.

## 12. Installation
Requires Python 3.13 (64-bit). The repository provides setup and execution instructions for Windows and Linux. macOS compatibility has not been independently confirmed in the project documentation.

**Windows 10/11 (PowerShell, no WSL or Docker):**
```powershell
cd path\to\SmartTicket-NLP
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1
```
`-ExecutionPolicy Bypass` applies to that one process only. The script creates `.venv`, installs `requirements.txt` and validates the environment (`-Recreate` rebuilds the venv, `-SkipValidation` skips the check). See [`WINDOWS_SETUP.md`](WINDOWS_SETUP.md).

**Linux / macOS:**
```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 13. Running the project
For a first run, prepare the environment and then choose **one** execution path: run the full unified pipeline, or run the individual stages in order. Do not run the full pipeline and then repeat its component stages unless you intentionally want to rerun them. After execution, use the validation and testing commands as described below, then launch the application.

| Step | Windows (PowerShell, from the project root) | Linux / macOS |
|---|---|---|
| Validate environment | `.\.venv\Scripts\python.exe validate_environment.py` | `.venv/bin/python validate_environment.py` |
| **Full pipeline** (+ pytest) | `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_windows.ps1` (`-SkipTests` to skip pytest) | `.venv/bin/python run_unified_pipeline.py` |
| Preprocessing only | `.\.venv\Scripts\python.exe run_preprocessing_pipeline.py` | `.venv/bin/python run_preprocessing_pipeline.py` |
| EDA only | `.\.venv\Scripts\python.exe EDA\EDA_Raneem.py` | `.venv/bin/python EDA/EDA_Raneem.py` |
| Feature engineering only | `.\.venv\Scripts\python.exe run_feature_engineering_pipeline.py` | `.venv/bin/python run_feature_engineering_pipeline.py` |
| Models + evaluation only | `.\.venv\Scripts\python.exe run_models_pipeline.py` | `.venv/bin/python run_models_pipeline.py` |
| Refresh inference manifest | `.\.venv\Scripts\python.exe Application\export_inference_bundle.py` | `.venv/bin/python Application/export_inference_bundle.py` |
| Generate reports | `.\.venv\Scripts\python.exe generate_reports.py` | `.venv/bin/python generate_reports.py` |
| Validate outputs | `.\.venv\Scripts\python.exe validate_outputs.py` | `.venv/bin/python validate_outputs.py` |
| **Application** | `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_app_windows.ps1` (`-Port`, `-NoBrowser`) | `.venv/bin/python -m streamlit run Application/app.py` |

The application opens locally at http://localhost:8501. Startup time and full-pipeline duration depend on the machine, installed dependencies, and whether intermediate artifacts already exist.

## 14. Testing and validation
```bash
.venv/bin/python -m pytest -q tests          # Windows: .\.venv\Scripts\python.exe -m pytest -q tests
```
48 automated tests covering data, preprocessing, features, models, inference, application behaviour, and pipeline integrity. Detailed results: [`TESTING_REPORT.md`](TESTING_REPORT.md), [`EXECUTION_AND_VALIDATION_REPORT.md`](EXECUTION_AND_VALIDATION_REPORT.md).

## 15. Reports and documentation
[`WINDOWS_SETUP.md`](WINDOWS_SETUP.md), [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md), [`METHODOLOGY.md`](METHODOLOGY.md), [`TESTING_REPORT.md`](TESTING_REPORT.md), [`EXECUTION_AND_VALIDATION_REPORT.md`](EXECUTION_AND_VALIDATION_REPORT.md), [`CHANGELOG.md`](CHANGELOG.md), [`Reports/Team_Contribution_Verification.md`](Reports/Team_Contribution_Verification.md), `Reports/Preprocessing/`, `Reports/FeatureEngineering/`, `Reports/Auto/` (generated), [`Models/Model_Comparison/Model_Comparison_Report.md`](Models/Model_Comparison/Model_Comparison_Report.md), [`Evaluation/Evaluation_Report.md`](Evaluation/Evaluation_Report.md).

## 16. Team contributions
| Area | Member | Contribution |
|---|---|---|
| Introduction, dataset selection | Hadeel (team leader) | Project introduction and objectives, selection of the Kaggle dataset, workflow overview |
| Preprocessing | Sara | Language detection and English filtering |
| | Remas | Duplicate and missing-value handling |
| | Safa | Text cleaning |
| | Hadeel | Tokenisation, lemmatisation, stop-words, German correction, ticket exclusion, final validation |
| EDA | Raneem | Post-preprocessing analysis and visualisations |
| Feature engineering | Hadeel / Sara / Remas / Raneem / Safa | TF-IDF / n-gram selection / numerical features / integration and imbalance validation / feature evaluation; shared transformers (Hadeel) |
| Models | Sara / Hadeel / Remas / Safa | Logistic Regression / Linear SVM / Multinomial Naive Bayes / Random Forest; shared modelling components (Hadeel) |
| Comparison and evaluation | Raneem | Model comparison, evaluation methodology, metrics, interpretation |
| Integration and validation | Hadeel | Requirements and environment unification, pipeline integration, Windows and Linux execution, re-runs and validation |
| Application | Hadeel | Streamlit application and inference integration |
| Documentation | Hadeel; team | Technical documentation; the team reviewed the presentation |

The team contribution summary reflects the agreed division of work and the corresponding project stages. The name **Remas** is used consistently throughout this README.

## 17. Project summary

SmartTicket-NLP brings together the team's work across dataset selection, preprocessing, exploratory analysis, feature engineering, model development, evaluation, and application integration. The final system includes four trained model families, a reproducible end-to-end workflow, saved inference artifacts, automated tests, technical reports, and a Streamlit interface for predicting a ticket's queue and priority.

The selected models are Linear SVM for queue classification and Logistic Regression for priority classification. The final held-out evaluation, pipeline components, and application artifacts are documented in the linked project reports.

The project was developed collaboratively by the five team members, with Hadeel leading dataset selection, several technical stages, final integration, and the Streamlit application.
