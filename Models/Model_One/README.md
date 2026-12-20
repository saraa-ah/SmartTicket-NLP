# Model One | Logistic Regression

The two trained bundles are in `artifacts/`. Open [the training report](reports/Model_One_Report.md)
for the selected settings and cross-validation scores. Training again is optional.

## Reproduce the Run

Run from the repository root (`SmartTicket-NLP`). The final saved bundles were trained and validated with **Python 3.13.18** and **scikit-learn 1.9.1**. Use the root [`requirements.txt`](../../requirements.txt) as the authoritative final environment specification for both training and loading the saved bundles.

**On Windows (PowerShell):**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python Models/Model_One/train_logistic_regression_one_file.py
```

**On Linux or WSL:**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python Models/Model_One/train_logistic_regression_one_file.py
```

In an existing compatible Python 3.13 environment, run `python Models/Model_One/train_logistic_regression_one_file.py`.
The script locates data relative to its own path and rewrites only Model One training outputs.

## Inputs

- `Data/Processed/train_Hadeel_english_corrected.csv.gz` supplies processed text, labels and IDs (15,497 rows).
- `Features/Remas/extra_features_train.csv` supplies the five unscaled numerical columns for Priority.
- `Models/Shared/` supplies the three target-specific shared group-aware cross-validation folds (`queue_cv_splits.npz` and `priority_cv_splits.npz`), CV summary (`cv_split_summary.csv`) and row IDs (`train_row_ids.csv`).
- The training ID lists in `Features/Remas/` and `Features/Safa/` are used to check row order.
- The selected configuration and both training matrices in `Features/Safa/` are checked
  after hyperparameter selection. Neither matrix is used for fitting.

## Verified Summary

- **Queue (`C = 10.0`):** CV Mean Macro F1 `0.333796` (± `0.008936`); mean train-validation Macro F1 gap `+66.11` pp (`99.49%` vs. `33.38%`).
- **Priority (`C = 1.0`):** CV Mean Macro F1 `0.424202` (± `0.002203`); mean train-validation Macro F1 gap `+49.71` pp (`92.13%` vs. `42.42%`).

## Outputs

| Path | Contents |
|---|---|
| `results/cv_fold_results.csv` | Scores for two targets, four C values and three folds (24 rows) |
| `results/cv_metrics_by_C.csv` | Mean and population standard deviation of each metric (8 rows) |
| `results/overfitting_by_fold.csv` | Paired training and validation Macro F1 scores, with the gap in percentage points (24 rows) |
| `results/best_hyperparameters.json` | Selected C per target, classifier and feature parameters |
| `artifacts/best_queue_logistic_regression.joblib` | Queue vectorizer and fitted classifier |
| `artifacts/best_priority_logistic_regression.joblib` | Priority vectorizer, scaler and fitted classifier |
| `reports/Model_One_Report.md` | Selected settings, overfitting analysis, training method and checks |

Use the two `cv_` files for model comparison. The [overfitting analysis](reports/Model_One_Report.md#overfitting-analysis)
compares training and validation predictions from the same model in each fold.
The diagnostic CSV stores both scores on a 0–1 scale and computes
`gap_pp = 100 * (train_macro_f1 - validation_macro_f1)`. These gaps do not affect the choice of C.

Each Joblib file contains a dictionary with `target`, `vectorizer`, `scaler`, `model`
and `numeric_columns`. Queue has no scaler. Priority uses the stored numeric column order
after the text block. No test evaluation is performed in this stage.
