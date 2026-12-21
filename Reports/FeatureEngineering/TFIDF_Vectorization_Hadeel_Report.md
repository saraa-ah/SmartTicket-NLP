# SmartTicket-NLP - Task 1: TF-IDF Vectorization Report

## Project information

- Task owner: Hadeel
- Generated: 2026-12-21 18:02:44
- Python: 3.13.18; scikit-learn: 1.9.1; scipy: 1.18.1; numpy: 2.5.3; pandas: 3.0.5
- Train input: `Rerun_Results/Data/Processed/train_Hadeel_english_corrected.csv.gz`
- Test input: `Rerun_Results/Data/Processed/test_Hadeel_model_ready.csv`

## Objective and methodology

Convert the `processed_text` column to sparse TF-IDF representations using (1,1) unigrams and (1,2) unigrams + bigrams.
Each vectorizer learns its vocabulary and IDF weights from training text only. The held-out test data is transformed without refitting.
No target labels, answer text, or metadata are used as TF-IDF features. No feature selection or model fitting is performed here.

## Dataset overview

| Metric | Train | Test |
|---|---:|---:|
| Rows | 15497 | 3873 |
| Columns | 31 | 31 |
| Missing processed text | 0 | 0 |
| Empty processed text | 0 | 0 |
| Duplicate source IDs | 0 | 0 |
| Unique groups | 8303 | 2052 |
| Flagged conflicting-label rows | 886 | 302 |

## TF-IDF settings

| Parameter | Value |
|---|---|
| `lowercase` | `False` |
| `token_pattern` | `\S+` |
| `stop_words` | `None` |
| `min_df` | `2` |
| `max_df` | `0.95` |
| `max_features` | `None` |
| `sublinear_tf` | `True` |
| `norm` | `l2` |
| `use_idf` | `True` |
| `smooth_idf` | `True` |
| `dtype` | `<class 'numpy.float32'>` |

## Results

| Metric | Unigrams | Unigrams + Bigrams |
|---|---:|---:|
| Train matrix shape | (15497, 3059) | (15497, 47713) |
| Test matrix shape | (3873, 3059) | (3873, 47713) |
| Total features | 3059 | 47713 |
| Unigrams | 3059 | 3059 |
| Bigrams | 0 | 44654 |
| Train nonzero elements | 518518 | 1047308 |
| Test nonzero elements | 130650 | 250579 |
| Train sparsity (%) | 98.90620300171776 | 99.85835864790823 |
| Test sparsity (%) | 98.89723635529398 | 99.86439976235177 |
| Time (seconds) | 0.26276067499998135 | 0.6503754410000511 |
| Train sparse memory (MB) | 4.015098571777344 | 8.049446105957031 |
| Test sparse memory (MB) | 1.0115585327148438 | 1.926544189453125 |

## Validation

| Scope | Check | Status | Detail |
|---|---|---|---|
| Dataset | train has required columns | PASS |  |
| Dataset | train is not empty | PASS |  |
| Dataset | train text is non-null | PASS |  |
| Dataset | train text is nonempty | PASS |  |
| Dataset | train text contains strings | PASS |  |
| Dataset | train source IDs are present and unique | PASS |  |
| Dataset | train groups are present | PASS |  |
| Dataset | train has no missing queue | PASS |  |
| Dataset | train has no missing priority | PASS |  |
| Dataset | test has required columns | PASS |  |
| Dataset | test is not empty | PASS |  |
| Dataset | test text is non-null | PASS |  |
| Dataset | test text is nonempty | PASS |  |
| Dataset | test text contains strings | PASS |  |
| Dataset | test source IDs are present and unique | PASS |  |
| Dataset | test groups are present | PASS |  |
| Dataset | test has no missing queue | PASS |  |
| Dataset | test has no missing priority | PASS |  |
| Dataset | previously leaked ticket 9697 absent from final test | PASS |  |
| Dataset | train and test source IDs do not overlap | PASS |  |
| Dataset | train and test groups do not overlap | PASS |  |
| Dataset | every test queue class also appears in train | PASS |  |
| Dataset | every test priority class also appears in train | PASS |  |
| Dataset | no identical processed_text appears in both train and test | PASS |  |
| Unigrams | train matrix has correct row count | PASS |  |
| Unigrams | train matrix is sparse CSR | PASS |  |
| Unigrams | train matrix has only finite values | PASS |  |
| Unigrams | train matrix has nonnegative weights | PASS |  |
| Unigrams | train matrix is float32 | PASS |  |
| Unigrams | test matrix has correct row count | PASS |  |
| Unigrams | test matrix is sparse CSR | PASS |  |
| Unigrams | test matrix has only finite values | PASS |  |
| Unigrams | test matrix has nonnegative weights | PASS |  |
| Unigrams | test matrix is float32 | PASS |  |
| Unigrams | train/test have identical feature dimensions | PASS |  |
| Unigrams | feature count matches vocabulary | PASS |  |
| Unigrams | vocabulary indices align with feature names | PASS |  |
| Unigrams | each feature occurs in at least 2 training tickets | PASS |  |
| Unigrams | vocabulary was fitted from training text | PASS |  |
| Saved files | tfidf_unigram_train.npz exists and is nonempty | PASS |  |
| Saved files | tfidf_unigram_test.npz exists and is nonempty | PASS |  |
| Saved files | unigram_vectorizer.joblib exists and is nonempty | PASS |  |
| Saved files | unigram train matrix shape preserved | PASS |  |
| Saved files | unigram train matrix values preserved | PASS |  |
| Saved files | unigram test matrix shape preserved | PASS |  |
| Saved files | unigram test matrix values preserved | PASS |  |
| Saved files | unigram vectorizer vocabulary preserved | PASS |  |
| Saved files | unigram vectorizer produces same transform | PASS |  |
| Unigrams + Bigrams | train matrix has correct row count | PASS |  |
| Unigrams + Bigrams | train matrix is sparse CSR | PASS |  |
| Unigrams + Bigrams | train matrix has only finite values | PASS |  |
| Unigrams + Bigrams | train matrix has nonnegative weights | PASS |  |
| Unigrams + Bigrams | train matrix is float32 | PASS |  |
| Unigrams + Bigrams | test matrix has correct row count | PASS |  |
| Unigrams + Bigrams | test matrix is sparse CSR | PASS |  |
| Unigrams + Bigrams | test matrix has only finite values | PASS |  |
| Unigrams + Bigrams | test matrix has nonnegative weights | PASS |  |
| Unigrams + Bigrams | test matrix is float32 | PASS |  |
| Unigrams + Bigrams | train/test have identical feature dimensions | PASS |  |
| Unigrams + Bigrams | feature count matches vocabulary | PASS |  |
| Unigrams + Bigrams | vocabulary indices align with feature names | PASS |  |
| Unigrams + Bigrams | each feature occurs in at least 2 training tickets | PASS |  |
| Unigrams + Bigrams | vocabulary was fitted from training text | PASS |  |
| Saved files | tfidf_bigram_train.npz exists and is nonempty | PASS |  |
| Saved files | tfidf_bigram_test.npz exists and is nonempty | PASS |  |
| Saved files | bigram_vectorizer.joblib exists and is nonempty | PASS |  |
| Saved files | bigram train matrix shape preserved | PASS |  |
| Saved files | bigram train matrix values preserved | PASS |  |
| Saved files | bigram test matrix shape preserved | PASS |  |
| Saved files | bigram test matrix values preserved | PASS |  |
| Saved files | bigram vectorizer vocabulary preserved | PASS |  |
| Saved files | bigram vectorizer produces same transform | PASS |  |
| Vocabulary | unigram vocabulary contains no bigrams | PASS |  |
| Vocabulary | bigram vocabulary includes bigrams | PASS |  |
| Vocabulary | all unigram features appear in combined vocabulary | PASS |  |

**75 / 75 checks passed.**

## Outputs

| File | Purpose |
|---|---|
| `Rerun_Results/Features/Hadeel/tfidf_unigram_train.npz` | Unigrams train |
| `Rerun_Results/Features/Hadeel/tfidf_unigram_test.npz` | Unigrams test |
| `Rerun_Results/Features/Hadeel/unigram_vectorizer.joblib` | Unigrams vectorizer |
| `Rerun_Results/Features/Hadeel/tfidf_bigram_train.npz` | Unigrams + Bigrams train |
| `Rerun_Results/Features/Hadeel/tfidf_bigram_test.npz` | Unigrams + Bigrams test |
| `Rerun_Results/Features/Hadeel/bigram_vectorizer.joblib` | Unigrams + Bigrams vectorizer |

## Limitations and next steps

- The `language` column is unreliable: 2586 training and 686 test rows are labelled `de`, but 2585 and 686 of them have `predicted_language` = `en`. Their `processed_text` is English. The column is not used as a feature.
- The whitespace token pattern retains punctuation and technical terms; feature selection may reduce low-value features.
- Test-only terms and terms appearing in fewer than two training tickets are excluded from the learned vocabulary.
- For cross-validation, fit feature selection and any TF-IDF tuning within each training fold and use group-aware splits by `group_id`.
- Do not use the held-out test set to choose features, hyperparameters, or the winning model.
