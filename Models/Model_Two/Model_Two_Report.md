# Model Two – Linear SVM Report

## Method
- Algorithm: LinearSVC
- Class weighting: balanced
- Cross-validation: Separate target-specific 3-fold stratified group-aware CV splits for Queue (`Models/Shared/queue_cv_splits.npz`) and Priority (`Models/Shared/priority_cv_splits.npz`), reused across all four model families within each target.
- TF-IDF: Unigrams and Bigrams.
- Queue: TF-IDF features only.
- Priority: TF-IDF + five numerical features.
- TF-IDF and `StandardScaler` (for Priority; Multinomial Naive Bayes separately uses clipped `MinMaxScaler`) fitted locally inside each training fold.
- The held-out test set was excluded from classifier training, transformation fitting, hyperparameter tuning, and CV model selection (while involved in documented preprocessing and descriptive validation).

## Hyperparameter Tuning
- Tested C values: [0.01, 0.1, 1.0, 10.0]

## Queue Results

| C | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| 0.01 | 0.3705 ± 0.0042 | 0.3141 ± 0.0086 | 0.3242 ± 0.0072 | 0.2863 ± 0.0061 |
| 0.10 | 0.3787 ± 0.0048 | 0.3141 ± 0.0095 | 0.3470 ± 0.0113 | 0.3240 ± 0.0106 |
| 1.00 | 0.3805 ± 0.0077 | 0.3598 ± 0.0198 | 0.3252 ± 0.0062 | 0.3355 ± 0.0112 |
| 10.00 | 0.3768 ± 0.0042 | 0.3762 ± 0.0285 | 0.3059 ± 0.0060 | 0.3260 ± 0.0120 |

Best C: 1.0
Best Mean Macro F1: 0.3355

## Priority Results

| C | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| 0.01 | 0.4554 ± 0.0072 | 0.4051 ± 0.0049 | 0.3942 ± 0.0077 | 0.3755 ± 0.0126 |
| 0.10 | 0.4525 ± 0.0053 | 0.4244 ± 0.0027 | 0.4188 ± 0.0014 | 0.4194 ± 0.0007 |
| 1.00 | 0.4516 ± 0.0037 | 0.4236 ± 0.0012 | 0.4198 ± 0.0019 | 0.4204 ± 0.0016 |
| 10.00 | 0.4465 ± 0.0028 | 0.4182 ± 0.0036 | 0.4140 ± 0.0042 | 0.4146 ± 0.0044 |

Best C: 1.0
Best Mean Macro F1: 0.4204

## Conclusion

The Linear SVM model was evaluated separately for Queue and Priority classification using three shared group-aware cross-validation folds.

Four values of C were tested: 0.01, 0.1, 1.0, and 10.0. Based on the highest mean Macro F1 score, C = 1.0 was selected for both targets.

The final cross-validation results were:
- Queue: Mean Macro F1 = 0.3355 ± 0.0112.
- Priority: Mean Macro F1 = 0.4204 ± 0.0016.

The model achieved a higher Macro F1 score for Priority classification than for Queue classification.
The final models were trained using the selected hyperparameters and saved for subsequent evaluation and comparison.

## Generated Files
- cv_fold_results.csv
- cv_metrics_by_C.csv
- best_hyperparameters.json
- best_queue_linear_svc.joblib
- best_priority_linear_svc.joblib
