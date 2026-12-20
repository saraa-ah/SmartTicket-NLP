# SmartTicket-NLP: Cross-Validation Model Comparison

## Methodology

The four models were compared using their existing cross-validation results across separate target-specific three-fold stratified group-aware CV splits (`Models/Shared/queue_cv_splits.npz` and `Models/Shared/priority_cv_splits.npz`), reused by all four model families within each target. No retraining was performed and the held-out test set was excluded from training, transformation fitting, hyperparameter tuning, and model selection (while participating in documented preprocessing and descriptive validation).

Macro F1 was the primary selection metric. All means and population standard deviations (ddof=0) were recalculated from the three saved folds per target.

Queue uses unigram and bigram TF-IDF. Priority uses the same text representation with five numerical features.

The original training scripts fit TF-IDF and numerical scalers locally inside each training fold. Logistic Regression, Linear SVM and Random Forest use balanced class weights and `StandardScaler` for Priority numerical features. Multinomial Naive Bayes uses clipped `MinMaxScaler(feature_range=(0, 1), clip=True)` to preserve non-negative Priority features and uniform class priors.

## Validation Audit

All 6 shared target/fold partitions passed row alignment, group overlap, processed-text overlap, class coverage and validation coverage checks.

The audit checks saved results and training scripts; it does not independently rerun historical model fitting.

## Results

### Queue

| model | selected_config | mean_accuracy | mean_macro_precision | mean_macro_recall | mean_macro_f1 | std_macro_f1 |
|---|---|---|---|---|---|---|
| Linear SVM | C=1.0 | 0.3805 | 0.3598 | 0.3252 | 0.3355 | 0.0112 |
| Logistic Regression | C=10.0 | 0.3896 | 0.3877 | 0.3184 | 0.3338 | 0.0089 |
| Random Forest | config_id=2, n_estimators=100, max_depth=None, min_samples_leaf=1 | 0.4011 | 0.4166 | 0.3102 | 0.3229 | 0.0005 |
| Multinomial Naive Bayes | alpha=0.01, prior_mode=uniform | 0.3781 | 0.3181 | 0.3116 | 0.3074 | 0.0040 |

**Best CV model:** Linear SVM. Mean Macro F1: 0.3355. Standard deviation: 0.0112.

Runner-up: Logistic Regression, 0.3338.

**Most stable model:** Random Forest, Macro F1 SD: 0.0005.

Stability is a secondary criterion and does not override the highest mean Macro F1.

### Priority

| model | selected_config | mean_accuracy | mean_macro_precision | mean_macro_recall | mean_macro_f1 | std_macro_f1 |
|---|---|---|---|---|---|---|
| Logistic Regression | C=1.0 | 0.4447 | 0.4240 | 0.4249 | 0.4242 | 0.0022 |
| Multinomial Naive Bayes | alpha=0.01, prior_mode=uniform | 0.4491 | 0.4229 | 0.4216 | 0.4215 | 0.0033 |
| Linear SVM | C=1.0 | 0.4516 | 0.4236 | 0.4198 | 0.4204 | 0.0016 |
| Random Forest | config_id=1, n_estimators=60, max_depth=None, min_samples_leaf=1 | 0.4643 | 0.4335 | 0.4194 | 0.4171 | 0.0060 |

**Best CV model:** Logistic Regression. Mean Macro F1: 0.4242. Standard deviation: 0.0022.

Runner-up: Multinomial Naive Bayes, 0.4215.

**Most stable model:** Linear SVM, Macro F1 SD: 0.0016.

Stability is a secondary criterion and does not override the highest mean Macro F1.

## Per-Class CV Analysis

Only Model Three provides saved per-class CV metrics. Comparable per-class metrics are unavailable for the other models and were not reconstructed by retraining.

### Queue - Multinomial Naive Bayes

| class | precision | recall | f1 | support_total |
|---|---|---|---|---|
| Billing and Payments | 0.7559 | 0.6599 | 0.7039 | 1520.0000 |
| Service Outages and Maintenance | 0.5191 | 0.6013 | 0.5571 | 627.0000 |
| Technical Support | 0.4421 | 0.5337 | 0.4831 | 4561.0000 |
| Product Support | 0.3402 | 0.2700 | 0.3009 | 2867.0000 |
| Customer Service | 0.2647 | 0.2952 | 0.2789 | 2273.0000 |
| IT Support | 0.2632 | 0.1700 | 0.2063 | 1859.0000 |
| Sales and Pre-Sales | 0.1265 | 0.2754 | 0.1731 | 461.0000 |
| Returns and Exchanges | 0.2317 | 0.1348 | 0.1703 | 794.0000 |
| Human Resources | 0.1743 | 0.1153 | 0.1383 | 321.0000 |
| General Inquiry | 0.0634 | 0.0607 | 0.0616 | 214.0000 |

Lowest class F1: General Inquiry (0.062).

Highest class F1: Billing and Payments (0.704).

### Priority - Multinomial Naive Bayes

| class | precision | recall | f1 | support_total |
|---|---|---|---|---|
| high | 0.5052 | 0.5383 | 0.5212 | 6021.0000 |
| medium | 0.4557 | 0.4532 | 0.4542 | 6277.0000 |
| low | 0.3077 | 0.2732 | 0.2893 | 3199.0000 |

Lowest class F1: low (0.289).

Highest class F1: high (0.521).

## Discussion

Logistic Regression estimates class probabilities, while Linear SVM maximizes the decision margin. Both are appropriate for sparse, high-dimensional text.

Naive Bayes is computationally efficient but assumes conditional independence between features.

Random Forest captures nonlinear relationships but may struggle with sparse text representations.

These explanations are plausible interpretations, not experimentally established causal effects.

## Limitations

Only three folds were used, so stability estimates do not establish statistical significance. The same folds were used for tuning and evaluation, which can yield optimistic CV estimates. Naive Bayes requires different scaling to preserve non-negative features. Hyperparameter grids also differ.

## Reproducibility

Run: python Models/Model_Comparison/compare_models.py

The frozen CV-selected models are recorded in cv_selection.json. Test results must not be used to change model selection or hyperparameters.

No original models, training scripts or shared cross-validation splits were modified.
