# SmartTicket-NLP - Final Holdout Test Evaluation

## Output Location

The existing root Evaluation directory was reused because no Models/Evaluation folder exists in the supplied project.

## Evaluation Protocol

The CV winners were frozen before opening the reserved test dataset. All original saved models and fitted preprocessing components were used without retraining, resampling or hyperparameter tuning.

Training records: 15,497

Test records: 3,873

Train-test overlap checks: {'source_row_id': 0, 'group_id': 0, 'processed_text': 0}

Record order, feature vocabulary and numerical feature order were verified. Naive Bayes uses its original nonnegative clipped MinMaxScaler for priority classification.

## Compatibility

All models, including Logistic Regression, use the same scikit-learn 1.9.1 environment.

Serialized model versions are checked against the runtime environment. Any version mismatch is reported in the evaluation audit.

| target | model | serialized_sklearn_version | runtime_sklearn_version | status |
|---|---|---|---|---|
| queue | Logistic Regression | 1.9.1 | 1.9.1 | MATCHED_VERSION |
| queue | Linear SVM | 1.9.1 | 1.9.1 | MATCHED_VERSION |
| queue | Multinomial Naive Bayes | 1.9.1 | 1.9.1 | MATCHED_VERSION |
| queue | Random Forest | 1.9.1 | 1.9.1 | MATCHED_VERSION |
| priority | Logistic Regression | 1.9.1 | 1.9.1 | MATCHED_VERSION |
| priority | Linear SVM | 1.9.1 | 1.9.1 | MATCHED_VERSION |
| priority | Multinomial Naive Bayes | 1.9.1 | 1.9.1 | MATCHED_VERSION |
| priority | Random Forest | 1.9.1 | 1.9.1 | MATCHED_VERSION |

Successful evaluations: 8/8.

Failed evaluations: 0.

## Queue Results

| model | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | mean_macro_f1 | test_minus_cv_macro_f1 | compatibility_status |
|---|---|---|---|---|---|---|---|---|
| Linear SVM | 0.3938 | 0.3718 | 0.3453 | 0.3538 | 0.3930 | 0.3355 | 0.0183 | MATCHED_VERSION |
| Random Forest | 0.4183 | 0.5264 | 0.3321 | 0.3512 | 0.4040 | 0.3229 | 0.0283 | MATCHED_VERSION |
| Logistic Regression | 0.3961 | 0.3946 | 0.3353 | 0.3499 | 0.3944 | 0.3338 | 0.0161 | MATCHED_VERSION |
| Multinomial Naive Bayes | 0.3834 | 0.3437 | 0.3288 | 0.3282 | 0.3837 | 0.3074 | 0.0209 | MATCHED_VERSION |

Highest observed test Macro F1: **Linear SVM (0.3538)**.
Compatibility status: MATCHED_VERSION.

Frozen CV choice: **Linear SVM**.

Observed test performance is descriptive and does not change model selection.
Selected model test Macro F1: 0.3538; change from CV: +0.0183.

### Per-class Performance

- Linear SVM: weakest class Sales and Pre-Sales (F1=0.168, recall=0.155, support=116); strongest class Billing and Payments (F1=0.700). Most frequent error: Product Support (25 records).
- Random Forest: weakest class Sales and Pre-Sales (F1=0.120, recall=0.069, support=116); strongest class Billing and Payments (F1=0.664). Most frequent error: Customer Service (37 records).
- Logistic Regression: weakest class Sales and Pre-Sales (F1=0.166, recall=0.138, support=116); strongest class Billing and Payments (F1=0.714). Most frequent error: Product Support (34 records).
- Multinomial Naive Bayes: weakest class General Inquiry (F1=0.105, recall=0.111, support=54); strongest class Billing and Payments (F1=0.708). Most frequent error: Product Support (14 records).

Mean class F1 across evaluated models:

| class | support | mean_f1 |
|---|---|---|
| Sales and Pre-Sales | 116.0000 | 0.1454 |
| General Inquiry | 54.0000 | 0.1767 |
| Human Resources | 80.0000 | 0.1839 |
| IT Support | 464.0000 | 0.2673 |
| Returns and Exchanges | 200.0000 | 0.2735 |
| Product Support | 716.0000 | 0.3127 |
| Customer Service | 567.0000 | 0.3373 |
| Technical Support | 1140.0000 | 0.4668 |
| Service Outages and Maintenance | 157.0000 | 0.5974 |
| Billing and Payments | 379.0000 | 0.6967 |

## Priority Results

| model | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | mean_macro_f1 | test_minus_cv_macro_f1 | compatibility_status |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.4518 | 0.4336 | 0.4355 | 0.4337 | 0.4549 | 0.4242 | 0.0095 | MATCHED_VERSION |
| Random Forest | 0.4751 | 0.4500 | 0.4314 | 0.4315 | 0.4637 | 0.4171 | 0.0144 | MATCHED_VERSION |
| Linear SVM | 0.4557 | 0.4275 | 0.4260 | 0.4264 | 0.4532 | 0.4204 | 0.0060 | MATCHED_VERSION |
| Multinomial Naive Bayes | 0.4449 | 0.4207 | 0.4211 | 0.4206 | 0.4435 | 0.4215 | -0.0010 | MATCHED_VERSION |

Highest observed test Macro F1: **Logistic Regression (0.4337)**.
Compatibility status: MATCHED_VERSION.

Frozen CV choice: **Logistic Regression**.

Observed test performance is descriptive and does not change model selection.
Selected model test Macro F1: 0.4337; change from CV: +0.0095.

### Per-class Performance

- Logistic Regression: weakest class low (F1=0.320, recall=0.348, support=797); strongest class high (F1=0.520). Most frequent error: medium (333 records).
- Random Forest: weakest class low (F1=0.262, recall=0.203, support=797); strongest class high (F1=0.530). Most frequent error: medium (406 records).
- Linear SVM: weakest class low (F1=0.284, recall=0.269, support=797); strongest class high (F1=0.520). Most frequent error: medium (350 records).
- Multinomial Naive Bayes: weakest class low (F1=0.298, recall=0.292, support=797); strongest class high (F1=0.514). Most frequent error: medium (321 records).

Mean class F1 across evaluated models:

| class | support | mean_f1 |
|---|---|---|
| low | 797.0000 | 0.2911 |
| medium | 1572.0000 | 0.4722 |
| high | 1504.0000 | 0.5209 |

## Generalization and Limitations

Test-minus-CV Macro F1 measures the observed difference from the three-fold CV mean. It is not a statistical significance test.

The final saved models were fitted on the full training set, while CV models were fitted on smaller training folds. Sampling variability and class imbalance may explain performance differences.

Macro F1 gives equal importance to each class. Accuracy and weighted F1 can favor majority classes.

The leakage checks cover recorded groups, source IDs and exact processed text, but do not establish that all semantic near-duplicates are absent.

Successful loading and deterministic predictions do not guarantee cross-version equivalence. This evaluation uses one runtime scikit-learn version for all models.

No model configuration or hyperparameter was changed using test results.

## Reproducibility

Run from the project root:

`.venv-linux/bin/python Evaluation/evaluate_models.py`

Input hashes, artifact hashes, record order and compatibility information are recorded in evaluation_manifest.json.
