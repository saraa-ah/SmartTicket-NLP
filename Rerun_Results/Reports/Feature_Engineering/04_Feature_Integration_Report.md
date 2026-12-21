# SmartTicket-NLP — Task 4: Feature Scaling, Integration & Verification

## 1. Project Information

- Generated: 2026-12-21T21:43:48
- Task owner output folder: `Rerun_Results/Features/Remas`
- Python: 3.13.15; scikit-learn: 1.9.1; SciPy: 1.18.1; NumPy: 2.5.3; pandas: 3.0.5

## 2. Task Objective

Validate the outputs of Tasks 1–3, independently reproduce Task 2's training-only experiments, analyze the five numerical features, fit StandardScaler on training data only, and integrate numeric features with the existing sparse TF-IDF matrices. No final model selection, hyperparameter tuning, class balancing, or final test evaluation is performed.

## 3. Input Validation

- Training rows: 15497 (expected 15497).
- Final test rows: 3873 (expected 3873).
- Task 2 comparison artifacts loaded from: `Rerun_Results/Features/Task2_FeatureSelection`.
- Task 3 numeric files: `Rerun_Results/Features/Remas/extra_features_train.csv` and `Rerun_Results/Features/Remas/extra_features_test.csv`.

## 4. Previous Stages Verification

Task 1 saved vectorizers were reloaded and used to transform the original training and test text. Those rebuilt matrices were compared with the saved NPZ matrices. Task 3 features were independently recalculated from the source datasets using the definitions in the supplied Task 3 script, then compared row-by-row with the saved feature CSVs.

- Unigram TF-IDF dimensions: train (15497, 3059); test (3873, 3059).
- Unigrams + Bigrams dimensions: train (15497, 47712); test (3873, 47712).
- Task 3 feature order: `word_count, char_count, subject_length, body_length, has_subject`.

## 5. Task 2 Reproducibility

The four configurations were rerun for both `queue` and `priority` using `SGDClassifier(loss='hinge', alpha=0.0001, max_iter=1000, tol=0.001, random_state=42)` and `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` grouped by `group_id`. TF-IDF and Chi-square selection were fitted inside each fold's training partition through a Pipeline. The held-out final test set and the precomputed full-training TF-IDF matrices were not used in these experiments.

| target | config_id | old_mean_macro_f1 | new_mean_macro_f1 | mean_difference | old_std_macro_f1 | new_std_macro_f1 | std_difference | comparison_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| queue | unigram_no_fs | 0.2947358738714818 | 0.29473587387148187 | 5.551115123125783e-17 | 0.0067617967593203 | 0.006761796759320338 | 3.8163916471489756e-17 | MATCH |
| queue | bigram_no_fs | 0.3206795860795267 | 0.3206795860795267 | 0.0 | 0.0048556986527509 | 0.004855698652750972 | 7.19910242530375e-17 | MATCH |
| queue | bigram_chi2_3000 | 0.2881729735434185 | 0.28817297354341853 | 5.551115123125783e-17 | 0.0034373939396761 | 0.003437393939676103 | 3.0357660829594124e-18 | MATCH |
| queue | bigram_chi2_10000 | 0.3107761312799135 | 0.3107761312799135 | 0.0 | 0.0064775734292718 | 0.006477573429271818 | 1.8214596497756474e-17 | MATCH |
| priority | unigram_no_fs | 0.3850991139614366 | 0.38509911396143665 | 5.551115123125783e-17 | 0.008702125314804 | 0.008702125314804096 | 9.540979117872439e-17 | MATCH |
| priority | bigram_no_fs | 0.4039604040161968 | 0.4039604040161968 | 0.0 | 0.0027572805544578 | 0.002757280554457802 | 2.168404344971009e-18 | MATCH |
| priority | bigram_chi2_3000 | 0.3802678492098286 | 0.3802678492098286 | 0.0 | 0.0011309505866782 | 0.0011309505866782502 | 5.0090140368830305e-17 | MATCH |
| priority | bigram_chi2_10000 | 0.3905859685514903 | 0.3905859685514903 | 0.0 | 0.0058325104121947 | 0.005832510412194737 | 3.642919299551295e-17 | MATCH |

- Comparison statuses: `{'MATCH': 8}`.
- Standard deviation is the population standard deviation (`ddof=0`), matching the Task 2 implementation.

## 6. Task 2 Performance Analysis

### Queue distribution

| class | count |
| --- | --- |
| Technical Support | 4561 |
| Product Support | 2867 |
| Customer Service | 2273 |
| IT Support | 1859 |
| Billing and Payments | 1520 |
| Returns and Exchanges | 794 |
| Service Outages and Maintenance | 627 |
| Sales and Pre-Sales | 461 |
| Human Resources | 321 |
| General Inquiry | 214 |

### Priority distribution

| class | count |
| --- | --- |
| medium | 6277 |
| high | 6021 |
| low | 3199 |

- **queue:** imbalance ratio = 21.31; identical text values associated with multiple labels = 0; groups with more than one queue label = 107.
- **priority:** imbalance ratio = 1.96; identical text values associated with multiple labels = 0; groups with more than one priority label = 93.
- `label_conflict_group` flagged rows = 886; flagged groups = 120.
- Text length from `processed_text`: mean 39.09 words, median 40.00, range 3–115 words.
- Unique processed-text ratio: 0.9978.

Interpretation: class imbalance is quantified from the training labels. Repeated identical text with different labels and group-level label disagreement are measurable overlap/conflict signals. Short or repetitive text may limit available evidence. The baseline is a linear hinge-loss classifier, and the whitespace token pattern (`\\S+`) preserves punctuation inside tokens; these are methodological limitations, not proof of a coding error. No balancing, tuning, or model change was performed.

## 7. Numerical Feature Analysis

| index | count | min | max | mean | median | std | skewness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| word_count | 15497.0 | 3.0 | 115.0 | 39.0938 | 40.0 | 16.7903 | -0.0821 |
| char_count | 15497.0 | 23.0 | 877.0 | 305.8706 | 310.0 | 131.3977 | -0.0595 |
| subject_length | 15497.0 | 0.0 | 234.0 | 36.8681 | 38.0 | 20.6083 | 0.0998 |
| body_length | 15497.0 | 15.0 | 1147.0 | 367.4485 | 372.0 | 178.7189 | -0.0807 |
| has_subject | 15497.0 | 0.0 | 1.0 | 0.8636 | 1.0 | 0.3432 | -2.1188 |

## 8. Feature Correlation

| index | word_count | char_count | subject_length | body_length | has_subject |
| --- | --- | --- | --- | --- | --- |
| word_count | 1.0 | 0.9914 | 0.0786 | 0.9833 | -0.0298 |
| char_count | 0.9914 | 1.0 | 0.0887 | 0.9844 | -0.0257 |
| subject_length | 0.0786 | 0.0887 | 1.0 | -0.0446 | 0.711 |
| body_length | 0.9833 | 0.9844 | -0.0446 | 1.0 | -0.1233 |
| has_subject | -0.0298 | -0.0257 | 0.711 | -0.1233 | 1.0 |

Correlations are descriptive only. No feature was removed because of correlation, and no outlier was deleted.

### Outlier analysis (training data, 1.5 × IQR rule)

| feature | q1 | q3 | iqr | lower_bound | upper_bound | outlier_count | outlier_percent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| word_count | 25.0 | 54.0 | 29.0 | -18.5 | 97.5 | 6 | 0.0387 |
| char_count | 197.0 | 420.0 | 223.0 | -137.5 | 754.5 | 6 | 0.0387 |
| subject_length | 27.0 | 49.0 | 22.0 | -6.0 | 82.0 | 252 | 1.6261 |
| body_length | 216.0 | 530.0 | 314.0 | -255.0 | 1001.0 | 8 | 0.0516 |
| has_subject | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 2114 | 13.6413 |

- Constant features: `None`.

### Missing values

| index | missing_values |
| --- | --- |
| word_count | 0 |
| char_count | 0 |
| subject_length | 0 |
| body_length | 0 |
| has_subject | 0 |

## 9. Feature Scaling

The five numerical columns were scaled with `StandardScaler`. This puts features measured on different numeric ranges onto comparable centered and scaled units. The scaler was fitted only on the 15,497 training rows and then applied unchanged to the final test rows. TF-IDF columns were not scaled. The saved scaler is `numerical_scaler.joblib`.

- Training scaler means: `[39.093825, 305.870556, 36.868104, 367.448474, 0.863587]`.
- Training scaler scales: `[16.789711, 131.393442, 20.607647, 178.71315, 0.343227]`.

## 10. Feature Integration

Integration used `scipy.sparse.hstack` with `format='csr'`. Text TF-IDF columns come first, followed by the five scaled numeric columns in this order: `word_count, char_count, subject_length, body_length, has_subject`.

## 11. Feature Matrix Dimensions

| Configuration | Train shape | Test shape | Train sparse MB | Test sparse MB |
|---|---:|---:|---:|---:|
| Unigrams + numerical | (15497, 3064) | (3873, 3064) | 6.88 | 1.73 |
| Unigrams + Bigrams + numerical | (15497, 47717) | (3873, 47717) | 12.93 | 3.10 |

Expected dimensions are 3,064 and 47,718 columns respectively when the Task 1 text vocabularies contain 3,059 and 47,713 features. The actual dimensions above are authoritative; any mismatch is also recorded in the validation table.

## 12. Memory Efficiency

All integrated outputs remain CSR sparse matrices. No full TF-IDF matrix was converted to a dense array. Only the five-column numerical block was scaled as a dense array before conversion to CSR for integration.

## 13. Reusable Feature Pipeline

`build_reusable_feature_pipeline(ngram_range=(1, 1) or (1, 2), chi2_k=None/3000/10000)` is included in `04_Feature_Integration.py`. Its shared `DataFrameColumnSelector` is imported from `Feature Engineering/feature_transformers.py` so serialized pipelines can be reloaded by Task 5. It uses a text branch (TF-IDF then optional Chi-square) and a numerical branch (StandardScaler), then combines them with FeatureUnion. For Task 5, fit the complete pipeline separately inside each training fold so the vocabulary, IDF, selector, and scaler are learned from that fold only.

## 14. Data Leakage Prevention

- Training/test IDs and groups are checked for overlap.
- `source_row_id` and `group_id` are retained only in the separate row-ID files.
- `queue`, `priority`, `answer`, language metadata, and identifiers are not included in the numerical or text feature matrices.
- Task 2 reproduction uses training data only and fold-local fitting.
- StandardScaler is fitted on training numeric features only.
- Final test data is transformed, never used to fit or select features.

## 15. Validation Results

| scope | check | status | detail |
| --- | --- | --- | --- |
| Input | Training: required columns present | PASS | missing=[] |
| Input | Training: expected row count | PASS | actual=15497, expected=15497 |
| Input | Training: source_row_id present and unique | PASS | unique IDs=15497 |
| Input | Training: group_id has no missing values | PASS |  |
| Input | Training: processed_text has no missing values | PASS |  |
| Input | Training: processed_text has no empty values | PASS |  |
| Input | Training: queue has no missing labels | PASS |  |
| Input | Training: priority has no missing labels | PASS |  |
| Input | Testing: required columns present | PASS | missing=[] |
| Input | Testing: expected row count | PASS | actual=3873, expected=3873 |
| Input | Testing: source_row_id present and unique | PASS | unique IDs=3873 |
| Input | Testing: group_id has no missing values | PASS |  |
| Input | Testing: processed_text has no missing values | PASS |  |
| Input | Testing: processed_text has no empty values | PASS |  |
| Input | Testing: queue has no missing labels | PASS |  |
| Input | Testing: priority has no missing labels | PASS |  |
| Input | No duplicate training source_row_id | PASS |  |
| Input | No duplicate testing source_row_id | PASS |  |
| Input | Train/test source_row_id do not overlap | PASS | overlap=0 |
| Input | Train/test group_id do not overlap | PASS | overlap=0 |
| Input | Ticket 9697 is absent from final test | PASS |  |
| Task 1 | unigram: vectorizer artifact exists | PASS | C:\Users\hadee\OneDrive\Desktop\nlp-project-all-fixed\SmartTicket-NLP-Final\SmartTicket-NLP-Fixed\Rerun_Results\Features\Hadeel\unigram_vectorizer.joblib |
| Task 1 | unigram: train artifact exists | PASS | C:\Users\hadee\OneDrive\Desktop\nlp-project-all-fixed\SmartTicket-NLP-Final\SmartTicket-NLP-Fixed\Rerun_Results\Features\Hadeel\tfidf_unigram_train.npz |
| Task 1 | unigram: test artifact exists | PASS | C:\Users\hadee\OneDrive\Desktop\nlp-project-all-fixed\SmartTicket-NLP-Final\SmartTicket-NLP-Fixed\Rerun_Results\Features\Hadeel\tfidf_unigram_test.npz |
| Task 1 | unigram: vocabulary feature count matches expected | PASS | actual=3059, expected=3059 |
| Task 1 | unigram: train matrix has correct rows | PASS | shape=(15497, 3059) |
| Task 1 | unigram: test matrix has correct rows | PASS | shape=(3873, 3059) |
| Task 1 | unigram: train/test feature dimensions match | PASS |  |
| Task 1 | unigram: train matrix is CSR | PASS |  |
| Task 1 | unigram: test matrix is CSR | PASS |  |
| Task 1 | unigram: saved train matrix matches saved vectorizer | PASS |  |
| Task 1 | unigram: saved test matrix matches saved vectorizer | PASS |  |
| Task 1 | unigram: matrices contain finite values | PASS |  |
| Task 1 | unigram: matrices contain no negative TF-IDF values | PASS |  |
| Task 1 | bigram: vectorizer artifact exists | PASS | C:\Users\hadee\OneDrive\Desktop\nlp-project-all-fixed\SmartTicket-NLP-Final\SmartTicket-NLP-Fixed\Rerun_Results\Features\Hadeel\bigram_vectorizer.joblib |
| Task 1 | bigram: train artifact exists | PASS | C:\Users\hadee\OneDrive\Desktop\nlp-project-all-fixed\SmartTicket-NLP-Final\SmartTicket-NLP-Fixed\Rerun_Results\Features\Hadeel\tfidf_bigram_train.npz |
| Task 1 | bigram: test artifact exists | PASS | C:\Users\hadee\OneDrive\Desktop\nlp-project-all-fixed\SmartTicket-NLP-Final\SmartTicket-NLP-Fixed\Rerun_Results\Features\Hadeel\tfidf_bigram_test.npz |
| Task 1 | bigram: vocabulary feature count matches expected | PASS | actual=47712, expected=47712 |
| Task 1 | bigram: train matrix has correct rows | PASS | shape=(15497, 47712) |
| Task 1 | bigram: test matrix has correct rows | PASS | shape=(3873, 47712) |
| Task 1 | bigram: train/test feature dimensions match | PASS |  |
| Task 1 | bigram: train matrix is CSR | PASS |  |
| Task 1 | bigram: test matrix is CSR | PASS |  |
| Task 1 | bigram: saved train matrix matches saved vectorizer | PASS |  |
| Task 1 | bigram: saved test matrix matches saved vectorizer | PASS |  |
| Task 1 | bigram: matrices contain finite values | PASS |  |
| Task 1 | bigram: matrices contain no negative TF-IDF values | PASS |  |
| Task 3 | Training: feature row count matches source | PASS | source=15497, features=15497 |
| Task 3 | Training: all five numeric features exist | PASS | missing=[] |
| Task 3 | Training: source_row_id is preserved | PASS |  |
| Task 3 | Training: group_id is preserved | PASS |  |
| Task 3 | Training: no missing numeric values | PASS |  |
| Task 3 | Training: numeric values are finite | PASS |  |
| Task 3 | Training: no negative numeric values | PASS |  |
| Task 3 | Training: has_subject is binary | PASS |  |
| Task 3 | Training: saved features match Task 3 definitions | PASS |  |
| Task 3 | Testing: feature row count matches source | PASS | source=3873, features=3873 |
| Task 3 | Testing: all five numeric features exist | PASS | missing=[] |
| Task 3 | Testing: source_row_id is preserved | PASS |  |
| Task 3 | Testing: group_id is preserved | PASS |  |
| Task 3 | Testing: no missing numeric values | PASS |  |
| Task 3 | Testing: numeric values are finite | PASS |  |
| Task 3 | Testing: no negative numeric values | PASS |  |
| Task 3 | Testing: has_subject is binary | PASS |  |
| Task 3 | Testing: saved features match Task 3 definitions | PASS |  |
| Task 2 config | saved config identifies Task 2 | PASS | Task 2 - N-grams & Feature Selection |
| Task 2 config | saved CV splitter is StratifiedGroupKFold | PASS |  |
| Task 2 config | saved classifier is SGDClassifier hinge | PASS |  |
| Task 2 CV (queue) | fold 1: no group overlap | PASS |  |
| Task 2 CV (queue) | fold 1: no source_row_id overlap | PASS |  |
| Task 2 CV (queue) | fold 1: train + validation covers dataset | PASS |  |
| Task 2 CV (queue) | fold 2: no group overlap | PASS |  |
| Task 2 CV (queue) | fold 2: no source_row_id overlap | PASS |  |
| Task 2 CV (queue) | fold 2: train + validation covers dataset | PASS |  |
| Task 2 CV (queue) | fold 3: no group overlap | PASS |  |
| Task 2 CV (queue) | fold 3: no source_row_id overlap | PASS |  |
| Task 2 CV (queue) | fold 3: train + validation covers dataset | PASS |  |
| Task 2 CV (queue) | each training row appears in exactly one validation fold | PASS |  |
| Task 2 CV (queue) | unigram_no_fs fold 1: classifier feature count valid | PASS | selected=2784, classifier=2784 |
| Task 2 CV (queue) | unigram_no_fs fold 2: classifier feature count valid | PASS | selected=2768, classifier=2768 |
| Task 2 CV (queue) | unigram_no_fs fold 3: classifier feature count valid | PASS | selected=2766, classifier=2766 |
| Task 2 CV (queue) | bigram_no_fs fold 1: classifier feature count valid | PASS | selected=36453, classifier=36453 |
| Task 2 CV (queue) | bigram_no_fs fold 2: classifier feature count valid | PASS | selected=36922, classifier=36922 |
| Task 2 CV (queue) | bigram_no_fs fold 3: classifier feature count valid | PASS | selected=36634, classifier=36634 |
| Task 2 CV (queue) | bigram_chi2_3000 fold 1: classifier feature count valid | PASS | selected=3000, classifier=3000 |
| Task 2 CV (queue) | bigram_chi2_3000 fold 2: classifier feature count valid | PASS | selected=3000, classifier=3000 |
| Task 2 CV (queue) | bigram_chi2_3000 fold 3: classifier feature count valid | PASS | selected=3000, classifier=3000 |
| Task 2 CV (queue) | bigram_chi2_10000 fold 1: classifier feature count valid | PASS | selected=10000, classifier=10000 |
| Task 2 CV (queue) | bigram_chi2_10000 fold 2: classifier feature count valid | PASS | selected=10000, classifier=10000 |
| Task 2 CV (queue) | bigram_chi2_10000 fold 3: classifier feature count valid | PASS | selected=10000, classifier=10000 |
| Task 2 CV (priority) | fold 1: no group overlap | PASS |  |
| Task 2 CV (priority) | fold 1: no source_row_id overlap | PASS |  |
| Task 2 CV (priority) | fold 1: train + validation covers dataset | PASS |  |
| Task 2 CV (priority) | fold 2: no group overlap | PASS |  |
| Task 2 CV (priority) | fold 2: no source_row_id overlap | PASS |  |
| Task 2 CV (priority) | fold 2: train + validation covers dataset | PASS |  |
| Task 2 CV (priority) | fold 3: no group overlap | PASS |  |
| Task 2 CV (priority) | fold 3: no source_row_id overlap | PASS |  |
| Task 2 CV (priority) | fold 3: train + validation covers dataset | PASS |  |
| Task 2 CV (priority) | each training row appears in exactly one validation fold | PASS |  |
| Task 2 CV (priority) | unigram_no_fs fold 1: classifier feature count valid | PASS | selected=2757, classifier=2757 |
| Task 2 CV (priority) | unigram_no_fs fold 2: classifier feature count valid | PASS | selected=2747, classifier=2747 |
| Task 2 CV (priority) | unigram_no_fs fold 3: classifier feature count valid | PASS | selected=2779, classifier=2779 |
| Task 2 CV (priority) | bigram_no_fs fold 1: classifier feature count valid | PASS | selected=36612, classifier=36612 |
| Task 2 CV (priority) | bigram_no_fs fold 2: classifier feature count valid | PASS | selected=36893, classifier=36893 |
| Task 2 CV (priority) | bigram_no_fs fold 3: classifier feature count valid | PASS | selected=36647, classifier=36647 |
| Task 2 CV (priority) | bigram_chi2_3000 fold 1: classifier feature count valid | PASS | selected=3000, classifier=3000 |
| Task 2 CV (priority) | bigram_chi2_3000 fold 2: classifier feature count valid | PASS | selected=3000, classifier=3000 |
| Task 2 CV (priority) | bigram_chi2_3000 fold 3: classifier feature count valid | PASS | selected=3000, classifier=3000 |
| Task 2 CV (priority) | bigram_chi2_10000 fold 1: classifier feature count valid | PASS | selected=10000, classifier=10000 |
| Task 2 CV (priority) | bigram_chi2_10000 fold 2: classifier feature count valid | PASS | selected=10000, classifier=10000 |
| Task 2 CV (priority) | bigram_chi2_10000 fold 3: classifier feature count valid | PASS | selected=10000, classifier=10000 |
| Task 2 comparison | previous Task 2 summary has required columns | PASS | columns=['target', 'config_id', 'configuration', 'ngram_range', 'feature_selection', 'k', 'fold_1_macro_f1', 'fold_2_macro_f1', 'fold_3_macro_f1', 'mean_macro_f1', 'std_macro_f1', 'mean_tfidf_features', 'mean_n_features', 'min_n_features', 'max_n_features', 'total_elapsed_sec'] |
| Task 2 reproducibility | all 8 Task 2 vs Task 4 mean/std comparisons match | PASS | 0 of 8 comparisons are not MATCH |
| Task 2 reproducibility | all 24 fold-level Macro F1 scores match | PASS | 0 of 24 fold scores are not MATCH |
| Scaling | scaled training values are finite | PASS |  |
| Scaling | scaled testing values are finite | PASS |  |
| Scaling | training scaled means are approximately zero | PASS |  |
| Scaling | training scaled standard deviations are approximately one | PASS |  |
| Scaling | scaler was fitted on training rows only | PASS |  |
| Integration | unigram: train row count preserved | PASS |  |
| Integration | unigram: test row count preserved | PASS |  |
| Integration | unigram: train/test column count matches | PASS |  |
| Integration | unigram: expected integrated feature count | PASS | actual=3064, expected=3064 |
| Integration | unigram: output matrices are CSR | PASS |  |
| Integration | unigram: output matrices are finite | PASS |  |
| Integration | bigram: train row count preserved | PASS |  |
| Integration | bigram: test row count preserved | PASS |  |
| Integration | bigram: train/test column count matches | PASS |  |
| Integration | bigram: expected integrated feature count | PASS | actual=47717, expected=47717 |
| Integration | bigram: output matrices are CSR | PASS |  |
| Integration | bigram: output matrices are finite | PASS |  |
| Saved outputs | unigram_integrated_train.npz: reload preserves shape | PASS |  |
| Saved outputs | unigram_integrated_train.npz: reload preserves values | PASS |  |
| Saved outputs | unigram_integrated_test.npz: reload preserves shape | PASS |  |
| Saved outputs | unigram_integrated_test.npz: reload preserves values | PASS |  |
| Saved outputs | bigram_integrated_train.npz: reload preserves shape | PASS |  |
| Saved outputs | bigram_integrated_train.npz: reload preserves values | PASS |  |
| Saved outputs | bigram_integrated_test.npz: reload preserves shape | PASS |  |
| Saved outputs | bigram_integrated_test.npz: reload preserves values | PASS |  |
| Saved outputs | numerical_scaler.joblib reloads | PASS |  |
| Saved outputs | task2_verification.csv exists and is nonempty | PASS |  |
| Saved outputs | task2_verification_fold_results.csv exists and is nonempty | PASS |  |
| Saved outputs | train_row_ids.csv exists and is nonempty | PASS |  |
| Saved outputs | test_row_ids.csv exists and is nonempty | PASS |  |
| Saved outputs | feature_config.json exists and is nonempty | PASS |  |

**Validation checks passed: 146 / 146. Failed: 0.**

## 16. Output Files

- `Features/Remas/unigram_integrated_train.npz`
- `Features/Remas/unigram_integrated_test.npz`
- `Features/Remas/bigram_integrated_train.npz`
- `Features/Remas/bigram_integrated_test.npz`
- `Features/Remas/numerical_scaler.joblib`
- `Features/Remas/feature_config.json`
- `Features/Remas/task2_verification.csv`
- `Features/Remas/task2_verification_fold_results.csv`
- `Features/Remas/train_row_ids.csv`
- `Features/Remas/test_row_ids.csv`
- `Reports/FeatureEngineering/04_Feature_Integration_Report.md`

## 17. Limitations

- Numeric features describe text length and subject availability, not semantic meaning.
- Outliers and correlated variables are reported but not removed.
- Differences from the previous Task 2 run may arise from environment or implementation differences; the measured deltas are provided above.
- This task does not select a final feature representation or train/evaluate a final model.

## 18. Conclusion

Task 4 validates prior artifacts, independently reproduces the Task 2 baseline experiments, analyzes and scales the five numeric features, and creates sparse integrated matrices for downstream work. Actual PASS/FAIL statuses are generated from executed checks rather than hard-coded.
