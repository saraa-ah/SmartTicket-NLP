# Project Structure

Actual layout (two levels, generated from the folder; `.git`, `.venv` and caches omitted).

```text
├── .gitattributes
├── .gitignore
├── Application/
│   ├── app.py
│   ├── export_inference_bundle.py
│   ├── inference.py
│   └── inference_manifest.json
├── Archive/
│   ├── Dataset_Preparation_Hadeel.md
│   ├── README_original_before_final_repair.md
│   ├── Remove_Leaked_Ticket.py
│   ├── Rerun_Results_before_full_run_20261221_174554/
│   ├── Rerun_Results_before_full_run_20261221_175512/
│   ├── auto_reports_backups/
│   ├── duplicate_pairs_review.csv
│   ├── model_pipeline_backups/
│   ├── test_Hadeel.csv
│   ├── test_Hadeel_english_corrected.csv
│   ├── train_Hadeel.csv.gz
│   └── unified_pipeline_backups/
├── CHANGELOG.md
├── Data/
│   ├── Processed/
│   └── rowdata.csv
├── Deliverables/
│   └── build/
├── EDA/
│   ├── EDA_Raneem.py
│   └── Figures_Raneem/
├── Evaluation/
│   ├── .gitkeep
│   ├── Evaluation_Report.md
│   ├── artifact_validation.csv
│   ├── evaluate_models.py
│   ├── evaluation_manifest.json
│   ├── priority_classification_report.csv
│   ├── priority_confusion_matrix.csv
│   ├── priority_confusion_matrix.png
│   ├── queue_classification_report.csv
│   ├── queue_confusion_matrix.csv
│   ├── queue_confusion_matrix.png
│   └── test_comparison.csv
├── Feature Engineering/
│   ├── 01_TFIDF_Vectorization_Hadeel.py
│   ├── 02_Ngrams_Feature_Selection_Sara.py
│   ├── 03_Additional_Feature_Engineering_Remas.py
│   ├── 04_Feature_Integration_Raneem.py
│   ├── 04_Imbalance_Validation.py
│   ├── 05_Feature_Evaluation_Safa.py
│   └── feature_transformers.py
├── Features/
│   ├── Hadeel/
│   ├── Remas/
│   ├── Safa/
│   ├── Sara/
│   └── Task2_FeatureSelection/
├── Models/
│   ├── Model_Comparison/
│   ├── Model_One/
│   ├── Model_Three/
│   ├── Model_Two/
│   ├── Random_Forest/
│   └── Shared/
├── Preprocessing/
│   ├── Dataset_Preparation_Hadeel.py
│   ├── Duplicates_Missing_Remas.py
│   ├── Exclude_Manual_Test_Ticket.py
│   ├── German_Text_Correction_Hadeel.py
│   ├── Text_Cleaning_Safa.py
│   ├── Validate_Preprocessing_Hadeel.py
│   └── language_filtering_sara.py
├── README.md
├── Reports/
│   ├── Auto/
│   ├── ClassImbalance/
│   ├── EDA/
│   ├── Execution_Logs/
│   ├── FeatureEngineering/
│   ├── Model_Pipeline/
│   ├── Preprocessing/
│   ├── Preservation_Audit.md
│   └── Team_Contribution_Verification.md
├── Rerun_Results/
│   ├── Data/
│   ├── EDA/
│   ├── Features/
│   └── Reports/
├── WINDOWS_SETUP.md
├── generate_reports.py
├── requirements.txt
├── run_app_windows.ps1
├── run_feature_engineering_pipeline.py
├── run_models_pipeline.py
├── run_pipeline_windows.ps1
├── run_preprocessing_pipeline.py
├── run_unified_pipeline.py
├── setup_windows.ps1
├── tests/
│   ├── conftest.py
│   ├── test_app_and_pipeline.py
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_inference.py
│   ├── test_models.py
│   └── test_preprocessing.py
├── validate_environment.py
└── validate_outputs.py
```

| Path | Role |
|---|---|
| `Data/` | `rowdata.csv` (raw, never modified) and `Processed/` (model-ready train/test, intermediate stage files) |
| `Preprocessing/` | Seven team scripts, one per stage |
| `EDA/` | `EDA_Raneem.py` and its figures |
| `Feature Engineering/` | Five numbered tasks plus `feature_transformers.py` |
| `Features/` | Saved vectorisers, scalers and matrices per author |
| `Models/` | Shared CV splits, four model folders, model comparison |
| `Evaluation/` | Held-out evaluation, confusion matrices, manifest |
| `Application/` | `app.py` (Streamlit), `inference.py`, `export_inference_bundle.py`, `inference_manifest.json` |
| `tests/` | Pytest suite |
| `Reports/` | Original reports, `Auto/` generated reports, `Execution_Logs/`, contribution verification, preservation audit |
| `Rerun_Results/` | Output of the latest preprocessing/EDA/feature run |
| `Archive/` | Everything replaced by a later run, old READMEs and backups. Nothing is deleted. |
| `Deliverables/` | Word documentation, PowerPoint, speaker guide, and the scripts that build them (`build/`) |
| `run_unified_pipeline.py` | One command for the whole pipeline (8 stages) |
| `run_*_pipeline.py` | Stage runners for preprocessing, feature engineering, models |
| `validate_environment.py`, `validate_outputs.py`, `generate_reports.py` | Environment check, result check, automatic reports |
| `setup_windows.ps1`, `run_pipeline_windows.ps1`, `run_app_windows.ps1` | Windows PowerShell entry points |

Individual team scripts are kept as separate files, each with its original author and responsibility.
