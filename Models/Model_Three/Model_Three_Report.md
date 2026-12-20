# Model Three – Multinomial Naive Bayes

## Methodology
- Separate MultinomialNB classifiers for Queue and Priority.
- Training rows: 15,497.
- Separate target-specific 3-fold stratified group-aware CV splits (`Models/Shared/queue_cv_splits.npz` and `Models/Shared/priority_cv_splits.npz`) were reused unchanged across all four model families within each target.
- TF-IDF and numerical scaling were fitted locally inside each training fold.
- Priority uses five numeric features scaled with clipped `MinMaxScaler(feature_range=(0, 1), clip=True)` to preserve non-negative inputs (whereas Logistic Regression, Linear SVM, and Random Forest use `StandardScaler`).
- The held-out test set was excluded from classifier training, transformation fitting, hyperparameter tuning, and model selection (while involved in documented preprocessing and descriptive validation).
- Hyperparameters were selected using mean Macro F1.

## Best cross-validation results

| Target | Alpha | Prior | Accuracy | Macro F1 | Macro F1 std |
|---|---:|---|---:|---:|---:|
| queue | 0.01 | uniform | 0.3781 | 0.3074 | 0.0040 |
| priority | 0.01 | uniform | 0.4491 | 0.4215 | 0.0033 |

## Per-class results

### Queue

| Class | Precision | Recall | F1 | Validation support |
|---|---:|---:|---:|---:|
| Technical Support | 0.442 | 0.534 | 0.483 | 4561 |
| Product Support | 0.340 | 0.270 | 0.301 | 2867 |
| Customer Service | 0.265 | 0.295 | 0.279 | 2273 |
| IT Support | 0.263 | 0.170 | 0.206 | 1859 |
| Billing and Payments | 0.756 | 0.660 | 0.704 | 1520 |
| Returns and Exchanges | 0.232 | 0.135 | 0.170 | 794 |
| Service Outages and Maintenance | 0.519 | 0.601 | 0.557 | 627 |
| Sales and Pre-Sales | 0.127 | 0.275 | 0.173 | 461 |
| Human Resources | 0.174 | 0.115 | 0.138 | 321 |
| General Inquiry | 0.063 | 0.061 | 0.062 | 214 |

### Priority

| Class | Precision | Recall | F1 | Validation support |
|---|---:|---:|---:|---:|
| medium | 0.456 | 0.453 | 0.454 | 6277 |
| high | 0.505 | 0.538 | 0.521 | 6021 |
| low | 0.308 | 0.273 | 0.289 | 3199 |

## Limitations and interpretation
- MultinomialNB assumes conditional independence between features.
- TF-IDF values are not raw token counts; this is a practical text-classification adaptation, not a perfect match to the multinomial event model.
- Appending scaled numeric features changes their contribution to the likelihood; their relative weight has not been separately optimized.
- Only three folds are available, so standard deviation is descriptive, not a confidence interval.
- Hyperparameters are selected and summarized on the same folds; the selected CV score may be mildly optimistic.
- The held-out test set is excluded from training, transformation fitting, hyperparameter tuning, and CV model selection until final held-out evaluation.

## Generated outputs
- results/cv_fold_results_all.csv
- results/cv_fold_results_queue.csv
- results/cv_fold_results_priority.csv
- results/cv_summary_mean_std.csv
- results/best_hyperparameters.json
- results/best_queue_per_class_metrics.csv
- results/best_priority_per_class_metrics.csv
- models/best_queue_multinomial_nb.joblib
- models/best_priority_multinomial_nb.joblib
- validation/fold_alignment_checks.csv
- validation/class_counts_per_fold.csv
- validation/non_negative_feature_checks.csv
- validation/final_validation.json
