# Model Two – Linear SVM Report

## Method
- Algorithm: LinearSVC
- Class weighting: balanced
- Cross-validation: 3 shared group-aware folds per target.
- TF-IDF: Unigrams and Bigrams.
- Queue: TF-IDF features only.
- Priority: TF-IDF + five numerical features.
- TF-IDF and StandardScaler fitted inside each training fold.
- Test data was not used during hyperparameter tuning.

## Hyperparameter Tuning
- Tested C values: [0.01, 0.1, 1.0, 10.0]

## Queue Results

| C | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| 0.01 | 0.3705 ± 0.0042 | 0.3141 ± 0.0086 | 0.3242 ± 0.0072 | 0.2863 ± 0.0061 |
| 0.10 | 0.3788 ± 0.0048 | 0.3143 ± 0.0094 | 0.3472 ± 0.0111 | 0.3242 ± 0.0104 |
| 1.00 | 0.3806 ± 0.0078 | 0.3600 ± 0.0197 | 0.3253 ± 0.0061 | 0.3356 ± 0.0111 |
| 10.00 | 0.3769 ± 0.0040 | 0.3763 ± 0.0285 | 0.3060 ± 0.0060 | 0.3261 ± 0.0119 |

Best C: 1.0
Best Mean Macro F1: 0.3356

## Priority Results

| C | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| 0.01 | 0.4554 ± 0.0073 | 0.4051 ± 0.0050 | 0.3942 ± 0.0078 | 0.3755 ± 0.0127 |
| 0.10 | 0.4525 ± 0.0053 | 0.4243 ± 0.0027 | 0.4187 ± 0.0015 | 0.4193 ± 0.0008 |
| 1.00 | 0.4517 ± 0.0037 | 0.4237 ± 0.0012 | 0.4198 ± 0.0019 | 0.4204 ± 0.0017 |
| 10.00 | 0.4467 ± 0.0026 | 0.4185 ± 0.0035 | 0.4143 ± 0.0041 | 0.4149 ± 0.0043 |

Best C: 1.0
Best Mean Macro F1: 0.4204

## Conclusion

The Linear SVM model was evaluated separately for Queue and Priority classification using three shared group-aware cross-validation folds.

Four values of C were tested: 0.01, 0.1, 1.0, and 10.0. Based on the highest mean Macro F1 score, C = 1.0 was selected for both targets.

The final cross-validation results were:
- Queue: Mean Macro F1 = 0.3356 ± 0.0111.
- Priority: Mean Macro F1 = 0.4204 ± 0.0017.

The model achieved a higher Macro F1 score for Priority classification than for Queue classification.
The final models were trained using the selected hyperparameters and saved for subsequent evaluation and comparison.

## Generated Files
- cv_fold_results.csv
- cv_metrics_by_C.csv
- best_hyperparameters.json
- best_queue_linear_svc.joblib
- best_priority_linear_svc.joblib
