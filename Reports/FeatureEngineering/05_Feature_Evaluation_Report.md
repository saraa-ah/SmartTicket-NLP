# SmartTicket-NLP
# Task 5: Feature Evaluation and Final Preparation

## 1. Project Information

- Project: SmartTicket-NLP
- Student: Safa
- Stage: Feature Engineering
- Task: Feature Evaluation and Final Preparation
- Branch: feature/task5-safa
- Classification targets: Queue and Priority
- Programming language: Python

## 2. Task Objective

The objective of Task 5 is to evaluate the feature representations developed during the previous feature engineering stages and select a suitable representation for each classification target.

The evaluation focuses on feature effectiveness, stability, dimensionality, computational efficiency, and reproducibility.

This task prepares the final feature matrices and reusable preprocessing pipelines for the modeling stage without performing final model selection, hyperparameter optimization, or final test evaluation.

## 3. Input Validation

The following datasets were used:

- Training: Data/Processed/train_Hadeel_english_corrected.csv.gz
- Testing: Data/Processed/test_Hadeel_model_ready.csv

| Dataset | Number of rows |
|---|---:|
| Training | 15497 |
| Testing | 3873 |
| Total | 19370 |

Input validation confirmed:

- Correct dataset sizes.
- Availability of required columns.
- Unique source row identifiers.
- No missing values in required columns.
- No empty processed text.
- No overlapping ticket identifiers.
- No overlapping groups between training and testing.
- Correct alignment of numerical features.
- Valid and finite numerical values.
- Correct numerical scaler parameters.
- Valid integrated feature matrices.

The original data split was preserved without resampling or additional text preprocessing.

## 4. Previous Stages Review

The feature representations developed in the previous stages were reviewed and reused.

The previous stages provided:

- Unigram TF-IDF features.
- Unigram and bigram TF-IDF features.
- Chi-square feature selection.
- Numerical features.
- StandardScaler.
- Integrated feature matrices.
- Reusable feature pipelines.

The five numerical features are:

1. word_count
2. char_count
3. subject_length
4. body_length
5. has_subject

Task 5 independently verified the reproducibility of the previous feature evaluation results.

The Task 2 versus Task 4 verification confirmed that all eight comparisons matched for both mean and standard deviation of Macro F1. Additionally, all 24 fold-level Macro F1 scores matched.

The subsequent Task 5 versus Task 4 automated comparison also produced 8/8 matches for both mean and standard deviation of Macro F1.

These results confirm consistency across the previous feature evaluation stages and the latest Task 5 implementation.

## 5. Experimental Configurations

Nine configurations were evaluated independently for each classification target.

| Experiment | Text representation | Chi-square | Numerical features |
|---|---|---|---|
| A | Unigrams | None | No |
| B | Unigrams | None | Yes |
| C | Unigrams + Bigrams | None | No |
| D | Unigrams + Bigrams | None | Yes |
| E | Unigrams + Bigrams | 3000 | No |
| F | Unigrams + Bigrams | 3000 | Yes |
| G | Unigrams + Bigrams | 10000 | No |
| H | Unigrams + Bigrams | 10000 | Yes |
| I | None | None | Yes |

The TF-IDF settings and numerical preprocessing (`StandardScaler` fitted locally within each training fold for experiments including numerical features: B, D, F, H, and I) were inherited from the reusable Task 4 pipeline. During final modeling, Multinomial Naive Bayes separately uses clipped `MinMaxScaler(feature_range=(0, 1), clip=True)` rather than `StandardScaler` to preserve non-negative Priority inputs.

Chi-square selection was applied to textual features only.

## 6. Cross-Validation Methodology

StratifiedGroupKFold was used with the following settings:

- Number of folds: 3
- Shuffle: True
- Random state: 42
- Grouping column: group_id

Separate target-specific three-fold splits were generated for `queue` and `priority` and reused across all nine experiments within each target (Queue and Priority do not share identical fold indices).

| Fold | Training rows | Validation rows |
|---|---:|---:|
| 1 | 10331 | 5166 |
| 2 | 10331 | 5166 |
| 3 | 10332 | 5165 |

Both targets passed the group separation and validation coverage checks.

All feature transformations were fitted independently within each training fold.

A total of 54 evaluations were performed:

9 experiments x 2 targets x 3 folds = 54 evaluations.

The following metrics were recorded:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Weighted F1
- Training time
- Number of features
- Matrix sparsity
- Sparse matrix memory usage

Macro F1 was used as the primary evaluation metric because it gives equal importance to all classes.

The population standard deviation of Macro F1 was calculated using ddof=0.

## 7. Baseline Classifier

SGDClassifier was used as a fixed baseline classifier for all experiments.

Classifier parameters:

- loss: hinge
- alpha: 0.0001
- max_iter: 1000
- tol: 0.001
- random_state: 42

The classifier settings remained unchanged across the experiments to ensure a consistent comparison.

The classifier was used only to evaluate feature representations (with fold-local `StandardScaler` on numerical features where applicable), not as a candidate in the final four-model comparison.

## 8. Queue Feature Evaluation

| Experiment | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | F1 Std |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.377428 | 0.318819 | 0.291528 | 0.295981 | 0.356213 | 0.007692 |
| B | 0.373621 | 0.334136 | 0.279973 | 0.290707 | 0.353788 | 0.005043 |
| C | 0.393624 | 0.405789 | 0.300010 | 0.320929 | 0.376782 | 0.005462 |
| D | 0.389946 | 0.374558 | 0.287303 | 0.304283 | 0.372397 | 0.004596 |
| E | 0.371297 | 0.297545 | 0.297823 | 0.288681 | 0.340397 | 0.004096 |
| F | 0.363232 | 0.315801 | 0.268264 | 0.276208 | 0.342103 | 0.001993 |
| G | 0.390914 | 0.362839 | 0.299005 | 0.311094 | 0.364358 | 0.006823 |
| H | 0.384849 | 0.346525 | 0.280311 | 0.294173 | 0.362968 | 0.004006 |
| I | 0.219463 | 0.129931 | 0.105284 | 0.087055 | 0.172496 | 0.009148 |

Experiment C achieved the highest mean Macro F1 of 0.320929.

The results indicate that combining unigrams and bigrams is beneficial for Queue classification.

Numerical features alone produced the lowest Macro F1.

Complete computational efficiency measurements are available in cv_summary.csv.

## 9. Priority Feature Evaluation

| Experiment | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | F1 Std |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.443569 | 0.400843 | 0.392924 | 0.385268 | 0.425382 | 0.008583 |
| B | 0.439182 | 0.397758 | 0.393238 | 0.388418 | 0.425310 | 0.008979 |
| C | 0.455378 | 0.420455 | 0.408221 | 0.404303 | 0.440669 | 0.003846 |
| D | 0.457637 | 0.421140 | 0.411097 | 0.407504 | 0.443750 | 0.001068 |
| E | 0.455894 | 0.407128 | 0.396220 | 0.380177 | 0.428102 | 0.001064 |
| F | 0.450022 | 0.399283 | 0.391229 | 0.375210 | 0.422584 | 0.005936 |
| G | 0.459895 | 0.420470 | 0.402782 | 0.390620 | 0.435232 | 0.005828 |
| H | 0.459508 | 0.422051 | 0.403259 | 0.392062 | 0.435743 | 0.004903 |
| I | 0.355036 | 0.332084 | 0.330843 | 0.324141 | 0.348862 | 0.001373 |

Experiment D achieved the highest mean Macro F1 of 0.407504.

Experiment G achieved the highest accuracy, but Experiment D provided a higher Macro F1.

Experiment D also demonstrated lower variability than Experiment C.

The improvement obtained by adding numerical features was small but consistent across all three folds.

## 10. Ablation Study

The ablation study evaluated the effect of adding or removing individual feature components.

The results below represent changes in Macro F1 expressed in percentage points.

| Comparison | Queue | Priority |
|---|---:|---:|
| A to C | +2.494742 | +1.903534 |
| A to B | -0.527475 | +0.315035 |
| C to D | -1.664611 | +0.320095 |
| C to E | -3.224763 | -2.412663 |
| C to G | -0.983458 | -1.368361 |
| E to F | -1.247346 | -0.496680 |
| G to H | -1.692164 | +0.144288 |
| G to E | -2.241304 | -1.044302 |
| H to F | -1.796487 | -1.685271 |
| I to A | +20.892599 | +6.112670 |
| I to C | +23.387341 | +8.016204 |

A total of 22 comparisons were completed across the two classification targets.

Adding bigrams improved performance in all three folds for both targets.

The full paired-fold analysis is available in ablation_results.csv.

## 11. Numerical Features Impact

Numerical features demonstrated different effects depending on the classification target.

For Queue classification, numerical features generally reduced Macro F1 when combined with textual representations.

Adding numerical features to the full unigram and bigram representation reduced Macro F1 by approximately 1.66 percentage points.

For Priority classification, adding numerical features to the full textual representation improved Macro F1 by approximately 0.32 percentage points.

This improvement occurred across all three folds.

Numerical features alone were insufficient to achieve the strongest performance for either target.

Therefore, numerical features were retained for Priority and excluded from the selected Queue representation.

## 12. Feature Selection Impact

Chi-square feature selection reduced dimensionality and sparse matrix memory usage.

However, reducing the representation to 3000 or 10000 textual features resulted in lower Macro F1 than the full textual representation for both targets.

The 10000-feature configurations performed better than the corresponding 3000-feature configurations.

Feature selection remains a useful alternative when computational resources are limited.

Nevertheless, the selected configurations prioritize observed Macro F1 performance over dimensionality reduction.

## 13. Computational Efficiency

Computational efficiency was evaluated using:

- Feature dimensionality.
- Training time.
- Matrix sparsity.
- Sparse matrix memory usage.

Queue configurations:

| Experiment | Mean features | Memory (MiB) | Sparsity |
|---|---:|---:|---:|
| A | 2772.67 | 2.675462 | 0.987938 |
| B | 2777.67 | 4.584649 | 0.986160 |
| C | 36670 | 5.324050 | 0.998172 |
| D | 36675 | 8.557531 | 0.998036 |
| E | 3000 | 1.086857 | 0.995570 |
| F | 3005 | 2.201742 | 0.993914 |
| G | 10000 | 2.808414 | 0.996487 |
| H | 10005 | 4.784078 | 0.995989 |
| I | 5 | 0.630578 | 0.000000 |

Priority configurations:

| Experiment | Mean features | Memory (MiB) | Sparsity |
|---|---:|---:|---:|
| A | 2761 | 2.675426 | 0.987887 |
| B | 2766 | 4.584596 | 0.986101 |
| C | 36718 | 5.324856 | 0.998174 |
| D | 36723 | 8.558740 | 0.998038 |
| E | 3000 | 0.852367 | 0.996562 |
| F | 3005 | 1.850007 | 0.994904 |
| G | 10000 | 1.901491 | 0.997638 |
| H | 10005 | 3.423692 | 0.997139 |
| I | 5 | 0.630578 | 0.000000 |

Training time includes feature fitting, training feature transformation, and baseline classifier training.

Validation transformation and prediction are excluded from this measurement.

Execution time may vary depending on system load.

Memory measurements represent the CSR training matrix storage, not the total process memory.

Exact training time measurements are recorded in cv_fold_results.csv and cv_summary.csv.

## 14. Comparative Analysis

For Queue classification, Experiment C achieved the highest Macro F1.

Experiment G provided a lower-dimensional alternative with lower matrix memory usage, but its Macro F1 was approximately 0.98 percentage points lower.

Experiment C also demonstrated lower Macro F1 variability than Experiment G.

For Priority classification, Experiment D achieved the highest Macro F1 and showed more consistent performance than Experiment C.

Experiment D required more matrix memory than Experiment C and the feature-selected alternatives.

The additional computational cost was accepted because the primary objective was to maximize Macro F1 while maintaining reasonable stability.

The observed improvements should not be interpreted as statistically proven superiority because only three cross-validation folds were evaluated.

## 15. Visualization

Eight figures were generated to support the comparative analysis.

### Queue Feature Configuration Comparison

![Queue comparison](../../Features/Safa/plots/queue_feature_comparison.png)

### Priority Feature Configuration Comparison

![Priority comparison](../../Features/Safa/plots/priority_feature_comparison.png)

### Macro F1 Comparison

![Macro F1](../../Features/Safa/plots/mean_macro_f1_comparison.png)

### Feature Count Comparison

![Feature count](../../Features/Safa/plots/mean_n_features_comparison.png)

### Numerical Features Impact

![Numerical impact](../../Features/Safa/plots/numerical_features_impact.png)

### Feature Selection Impact

![Feature selection](../../Features/Safa/plots/feature_selection_impact.png)

### Training Time Comparison

![Training time](../../Features/Safa/plots/mean_training_time_comparison.png)

### Performance vs Dimensionality

![Performance vs dimensionality](../../Features/Safa/plots/performance_vs_dimensionality.png)

## 16. Selected Feature Configurations

### Queue

- Selected experiment: C
- Representation: Unigrams + Bigrams
- N-gram range: (1, 2)
- Chi-square selection: None
- Numerical features: No
- Mean Macro F1: 0.320929
- Standard deviation: 0.005462
- Mean feature count: 36670

Experiment C was selected because it achieved the highest Macro F1 for Queue classification.

### Priority

- Selected experiment: D
- Representation: Unigrams + Bigrams + Numerical Features
- N-gram range: (1, 2)
- Chi-square selection: None
- Numerical features: Yes
- Mean Macro F1: 0.407504
- Standard deviation: 0.001068
- Mean feature count: 36723

Experiment D was selected because it achieved the highest Macro F1 and demonstrated stable performance across folds.

These selections are provisional feature configurations for the modeling stage.

The selection rule prioritizes Macro F1, followed by stability and memory usage in the event of a tie.

## 17. Final Feature Preparation

After feature configuration selection, the corresponding feature pipelines were fitted on the complete training dataset.

The testing dataset was transformed using the fitted training pipelines without additional fitting.

The final feature matrices were saved in sparse CSR format.

| Matrix | Rows | Features |
|---|---:|---:|
| Queue Train | 15497 | 47713 |
| Queue Test | 3873 | 47713 |
| Priority Train | 15497 | 47718 |
| Priority Test | 3873 | 47718 |

The final feature counts are higher than the cross-validation averages because the final pipelines were fitted on the complete training dataset.

Feature names and feature order were stored in selected_feature_config.json.

Training and testing row identifiers were stored separately to preserve alignment.

No final classifier was trained on these complete feature matrices during this task.

## 18. Data Leakage Prevention

The following measures were applied to prevent leakage during feature evaluation:

- The original training and testing split was preserved.
- Group identifiers were used for group-aware cross-validation.
- No groups were shared between training and validation folds.
- TF-IDF was fitted on training folds only.
- Chi-square selection was fitted on training folds only.
- Numerical scaling was fitted on training folds only.
- Validation data was transformed without fitting.
- Prefitted full-training feature matrices were not used for cross-validation.
- Testing data was not used for configuration selection.
- Testing labels were not used for classifier evaluation.
- Identifiers and target labels were excluded from the feature inputs.

The final pipelines were fitted on the complete training dataset only after configuration selection.

No final test predictions or final test performance metrics were produced.

## 19. Final Validation Results

The final automated validation (`Features/Safa/final_validation_results.csv`) produced the following results (30 pipeline, matrix, and row-alignment checks plus 1 Task 4 vs. Task 5 mean/std comparison check):

| Validation metric | Result |
|---|---:|
| Total checks | 31 |
| Passed | 31 |
| Failed | 0 |

The checks confirmed:

- Successful pipeline reloading.
- Correct matrix dimensions.
- Correct feature counts.
- CSR matrix format.
- Finite matrix values.
- Reproducible feature transformations.
- Correct source row identifier alignment.
- Correct group identifier alignment.

Additional independent checks confirmed:

- Independent Python process pipeline loading: PASS.
- Task 2 versus Task 4 mean and standard deviation comparison: 8/8 MATCH.
- All 24 fold-level Macro F1 comparisons between Task 2 and Task 4: MATCH.
- Task 5 versus Task 4 mean and standard deviation comparison: 8/8 MATCH.
- Training file SHA-256 comparison against Git HEAD: PASS.
- Testing file normalized SHA-256 comparison against Git HEAD: PASS.
- No tracked file differences were reported by git diff HEAD --stat before final submission preparation.

The raw testing file SHA-256 initially differed from the Git version because the Windows working copy used CRLF line endings while Git stored LF line endings.

After normalizing line endings in memory, the SHA-256 comparison passed.

The original testing file was not modified during this validation.

These checks confirm that the latest Task 5 results are reproducible and consistent with the verified previous-stage outputs.

## 20. Output Files

Implementation:

- Feature Engineering/05_Feature_Evaluation_Safa.py

Report:

- Reports/FeatureEngineering/05_Feature_Evaluation_Report.md

Output directory:

- Features/Safa/

Evaluation files:

- cv_fold_results.csv
- cv_summary.csv
- ablation_results.csv
- previous_stages_comparison.csv
- final_validation_results.csv
- selected_feature_config.json

Final feature matrices:

- queue_train_features.npz
- queue_test_features.npz
- priority_train_features.npz
- priority_test_features.npz

Reusable feature pipelines:

- queue_feature_pipeline.joblib
- priority_feature_pipeline.joblib

Row identifiers:

- train_row_ids.csv
- test_row_ids.csv

Visualization directory:

- Features/Safa/plots/

The visualization directory contains the eight generated figures listed in Section 15.

## 21. Limitations

The evaluation has the following limitations:

- Only one fixed baseline classifier was used.
- Only three cross-validation folds were evaluated.
- Class imbalance may affect classification performance.
- Label conflicts within groups may limit achievable performance.
- Some feature configurations require higher dimensionality.
- Training time depends on the execution environment.
- The selected configurations may not be optimal for every future classifier.
- Small differences in Macro F1 should be interpreted cautiously.
- Final testing performance has not yet been evaluated.

The reported results represent feature evaluation performance rather than final model performance.

## 22. Recommendations for Modeling

The modeling stage should start with:

- Experiment C for Queue classification.
- Experiment D for Priority classification.

Alternative reduced-dimensionality configurations may be considered when computational efficiency becomes a priority.

Future modeling should consider Macro F1, class-level performance, confusion matrices, and the effect of class imbalance.

Group-aware validation should remain in use during model selection.

If additional cross-validation is performed, feature preprocessing (TF-IDF and numerical scaling: `StandardScaler` for linear/tree models, or clipped `MinMaxScaler` for Multinomial Naive Bayes to preserve non-negative inputs) should be fitted independently within each training fold rather than using the prefitted final feature matrices.

Hyperparameter optimization and model comparison should be performed separately during the modeling stage.

The original testing dataset was excluded from classifier training, transformation fitting, hyperparameter tuning, and model selection, while participating in documented preprocessing, transform-only preparation, and descriptive validation prior to final held-out evaluation.

To load the saved pipelines, the Feature Engineering directory must be available on the Python import path because the pipelines reuse the Task 4 DataFrameColumnSelector.

Example:

    import sys
    import joblib

    sys.path.insert(0, "Feature Engineering")

    queue_pipeline = joblib.load(
        "Features/Safa/queue_feature_pipeline.joblib"
    )

    priority_pipeline = joblib.load(
        "Features/Safa/priority_feature_pipeline.joblib"
    )

The loading example assumes execution from the project root directory.

Compatible Python and library versions should be used when loading the serialized pipelines.

The modeling stage must preserve row alignment and feature order.

## 23. Conclusion

Task 5 successfully evaluated nine feature configurations for each classification target using group-aware cross-validation.

A total of 54 evaluations and 22 ablation comparisons were completed.

The best observed Queue representation was Experiment C, achieving a mean Macro F1 of 0.320929.

The best observed Priority representation was Experiment D, achieving a mean Macro F1 of 0.407504.

Final feature matrices, reusable pipelines, row identifiers, evaluation results, and visualizations were generated successfully.

All 31 final automated validation checks in `Features/Safa/final_validation_results.csv` passed (30 pipeline/matrix/alignment checks plus 1 Task 4 vs. Task 5 comparison check).

The Task 2 versus Task 4 verification confirmed that all eight mean and standard deviation comparisons matched, along with all 24 fold-level Macro F1 scores.

The Task 5 versus Task 4 comparison also confirmed 8/8 matches for both mean and standard deviation of Macro F1.

The prepared feature representations provide a reproducible starting point for the subsequent modeling stage while preserving the original data split and preventing leakage during feature evaluation.