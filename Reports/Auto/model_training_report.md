# Model Training Report (automatic)

_Generated automatically by `generate_reports.py` on 2026-12-21 22:34:00 Jordan Standard Time. All values are computed from the files listed under **Sources**; nothing is hard-coded._

**Sources**
- `Models/Model_Comparison/cv_comparison.csv`
- `Models/Model_Comparison/cv_selection.json`
- `Models/Shared/cv_split_summary.csv`

Four model families were trained for each of two targets (queue, priority) with **3-fold group-aware cross-validation** on the training set only. Selection metric: `mean_macro_f1` (tie-break: lower population macro F1 standard deviation).

## Shared cross-validation splits

| target | fold | training_rows | validation_rows | group_overlap |
|---|---|---|---|---|
| queue | 1 | 10,331 | 5,166 | PASS |
| queue | 2 | 10,331 | 5,166 | PASS |
| queue | 3 | 10,332 | 5,165 | PASS |
| priority | 1 | 10,331 | 5,166 | PASS |
| priority | 2 | 10,331 | 5,166 | PASS |
| priority | 3 | 10,332 | 5,165 | PASS |

## Cross-validation comparison (validation folds)

| target | model | selected_config | n_folds | mean_accuracy | mean_macro_precision | mean_macro_recall | mean_macro_f1 | std_macro_f1 | cv_rank | selected_by_cv |
|---|---|---|---|---|---|---|---|---|---|---|
| priority | Logistic Regression | C=1.0 | 3 | 0.4452 | 0.4245 | 0.4254 | 0.4247 | 0.0022 | 1 | 1 |
| priority | Multinomial Naive Bayes | alpha=0.01, prior_mode=uniform | 3 | 0.4492 | 0.4230 | 0.4217 | 0.4217 | 0.0032 | 2 | 0 |
| priority | Linear SVM | C=1.0 | 3 | 0.4517 | 0.4237 | 0.4198 | 0.4204 | 0.0017 | 3 | 0 |
| priority | Random Forest | config_id=1, n_estimators=60, max_depth=None, min_samples_leaf=1 | 3 | 0.4657 | 0.4330 | 0.4204 | 0.4177 | 0.0033 | 4 | 0 |
| queue | Linear SVM | C=1.0 | 3 | 0.3806 | 0.3600 | 0.3253 | 0.3356 | 0.0111 | 1 | 1 |
| queue | Logistic Regression | C=10.0 | 3 | 0.3891 | 0.3880 | 0.3185 | 0.3341 | 0.0095 | 2 | 0 |
| queue | Random Forest | config_id=2, n_estimators=100, max_depth=None, min_samples_leaf=1 | 3 | 0.4005 | 0.4250 | 0.3114 | 0.3250 | 0.0014 | 3 | 0 |
| queue | Multinomial Naive Bayes | alpha=0.01, prior_mode=uniform | 3 | 0.3781 | 0.3182 | 0.3116 | 0.3074 | 0.0041 | 4 | 0 |

## Selected models (frozen before test evaluation)

| target | selected model |
|---|---|
| queue | Linear SVM |
| priority | Logistic Regression |

## Saved model artifacts

| model | module | target | artifact | exists | size_mb | sha256_16 |
|---|---|---|---|---|---|---|
| Logistic Regression | Model_One (Sara) | queue | Models/Model_One/artifacts/best_queue_logistic_regression.joblib | 1 | 2.2400 | a8d9679f0a0330c9 |
| Logistic Regression | Model_One (Sara) | priority | Models/Model_One/artifacts/best_priority_logistic_regression.joblib | 1 | 1.5700 | ca025f8678029de6 |
| Linear SVM | Model_Two (Hadeel) | queue | Models/Model_Two/best_queue_linear_svc.joblib | 1 | 4.9900 | 64290084969b777f |
| Linear SVM | Model_Two (Hadeel) | priority | Models/Model_Two/best_priority_linear_svc.joblib | 1 | 2.3200 | 5bf7aee47ffd0c42 |
| Multinomial Naive Bayes | Model_Three (Remas) | queue | Models/Model_Three/models/best_queue_multinomial_nb.joblib | 1 | 8.8100 | 9622481ff6dfdcc7 |
| Multinomial Naive Bayes | Model_Three (Remas) | priority | Models/Model_Three/models/best_priority_multinomial_nb.joblib | 1 | 3.4700 | 461e21086233a518 |
| Random Forest | Random_Forest (Safa) | queue | Models/Random_Forest/best_queue_model.joblib | 1 | 27.8400 | 851b958b6399d87a |
| Random Forest | Random_Forest (Safa) | priority | Models/Random_Forest/best_priority_model.joblib | 1 | 12.3700 | ad8988bc0de3553e |

All eight artifacts present: **True**
