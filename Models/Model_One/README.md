# Model One | Logistic Regression

The two trained bundles are in `artifacts/`. Open [the training report](reports/Model_One_Report.md)
for the selected settings and cross-validation scores. Training again is optional.

## Reproduce the run on Windows

Use PowerShell from the extracted project root (`SmartTicket-NLP-main`). The commands
below use an isolated Python 3.12 environment and the requirements for Model One.
The root requirements file belongs to the earlier stages and pins different versions.
Use the model-specific versions to load the saved bundles as well.

```powershell
py -3.12 -m venv .venv-model-one
.\.venv-model-one\Scripts\python.exe -m pip install -r Models\Model_One\requirements.txt
.\.venv-model-one\Scripts\python.exe Models\Model_One\train_logistic_regression_one_file.py
```

In an existing compatible environment, use `python Models/Model_One/train_logistic_regression_one_file.py`.
The script locates data relative to its own path. It rewrites only Model One training outputs.

## Inputs

- `Data/Processed/train_Hadeel_english_corrected.csv.gz` supplies processed text, labels and IDs.
- `Features/Remas/extra_features_train.csv` supplies the five unscaled numerical columns for Priority.
- `Models/Shared/` supplies the two existing split files, CV summary and row IDs.
- The training ID lists in `Features/Remas/` and `Features/Safa/` are used to check row order.
- The selected configuration and both training matrices in `Features/Safa/` are checked
  after hyperparameter selection. Neither matrix is used for fitting.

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
