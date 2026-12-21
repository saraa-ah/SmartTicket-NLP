# Feature Engineering Report (automatic)

_Generated automatically by `generate_reports.py` on 2026-12-21 22:34:00 Jordan Standard Time. All values are computed from the files listed under **Sources**; nothing is hard-coded._

**Sources**
- `Features/Safa/selected_feature_config.json`
- `Features/Hadeel/bigram_vectorizer.joblib`
- `Features/Remas/extra_features_train.csv`

## TF-IDF configuration (Task 1, fitted on training data only)

| parameter | value |
|---|---|
| ngram_range | (1, 2) |
| lowercase | False |
| token_pattern | \S+ |
| min_df | 2 |
| max_df | 0.95 |
| sublinear_tf | True |
| norm | l2 |

- Unigram vocabulary: **3,059** terms; unigram+bigram vocabulary: **47,712** terms.

## Additional numerical features (Task 3, training statistics)

| feature | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| word_count | 15497.00 | 39.09 | 16.79 | 3.00 | 25.00 | 40.00 | 54.00 | 115.00 |
| char_count | 15497.00 | 305.87 | 131.40 | 23.00 | 197.00 | 310.00 | 420.00 | 877.00 |
| subject_length | 15497.00 | 36.87 | 20.61 | 0.00 | 27.00 | 38.00 | 49.00 | 234.00 |
| body_length | 15497.00 | 367.45 | 178.72 | 15.00 | 216.00 | 372.00 | 530.00 | 1147.00 |
| has_subject | 15497.00 | 0.86 | 0.34 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Selected feature configuration (Task 5) and output dimensions

- **Queue**: experiment C, n-grams [1, 2], chi2_k=None, numeric=False, baseline CV macro-F1 0.3207, final train shape (15497, 47712), test shape (3873, 47712)
- **Priority**: experiment D, n-grams [1, 2], chi2_k=None, numeric=True, baseline CV macro-F1 0.4057, final train shape (15497, 47717), test shape (3873, 47717)

| target | split | rows | columns | nonzeros | sparsity |
|---|---|---|---|---|---|
| queue | train | 15,497 | 47,712 | 1,047,307 | 0.9986 |
| queue | test | 3,873 | 47,712 | 250,579 | 0.9986 |
| priority | train | 15,497 | 47,717 | 1,124,792 | 0.9985 |
| priority | test | 3,873 | 47,717 | 269,944 | 0.9985 |

## Task 2 n-gram / chi-square comparison (CV summary)

| target | config_id | configuration | ngram_range | feature_selection | k | fold_1_macro_f1 | fold_2_macro_f1 | fold_3_macro_f1 | mean_macro_f1 | std_macro_f1 | mean_tfidf_features | mean_n_features | min_n_features | max_n_features | total_elapsed_sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| queue | unigram_no_fs | Unigrams without Feature Selection | (1, 1) | nan | All | 0.2853 | 0.2983 | 0.3006 | 0.2947 | 0.0068 | 2772.6667 | 2772.6667 | 2,766 | 2,784 | 2.1838 |
| queue | bigram_no_fs | Unigrams + Bigrams without Feature Selection | (1, 2) | nan | All | 0.3167 | 0.3275 | 0.3178 | 0.3207 | 0.0049 | 36669.6667 | 36669.6667 | 36,453 | 36,922 | 4.7289 |
| queue | bigram_chi2_3000 | Unigrams + Bigrams with SelectKBest(chi2, k=3000) | (1, 2) | chi2 | 3000 | 0.2896 | 0.2915 | 0.2834 | 0.2882 | 0.0034 | 36669.6667 | 3000.0000 | 3,000 | 3,000 | 3.7246 |
| queue | bigram_chi2_10000 | Unigrams + Bigrams with SelectKBest(chi2, k=10000) | (1, 2) | chi2 | 10000 | 0.3114 | 0.3026 | 0.3184 | 0.3108 | 0.0065 | 36669.6667 | 10000.0000 | 10,000 | 10,000 | 3.8717 |
| priority | unigram_no_fs | Unigrams without Feature Selection | (1, 1) | nan | All | 0.3974 | 0.3792 | 0.3787 | 0.3851 | 0.0087 | 2761.0000 | 2761.0000 | 2,747 | 2,779 | 1.6730 |
| priority | bigram_no_fs | Unigrams + Bigrams without Feature Selection | (1, 2) | nan | All | 0.4071 | 0.4004 | 0.4044 | 0.4040 | 0.0028 | 36717.3333 | 36717.3333 | 36,612 | 36,893 | 3.8053 |
| priority | bigram_chi2_3000 | Unigrams + Bigrams with SelectKBest(chi2, k=3000) | (1, 2) | chi2 | 3000 | 0.3788 | 0.3804 | 0.3816 | 0.3803 | 0.0011 | 36717.3333 | 3000.0000 | 3,000 | 3,000 | 3.5690 |
| priority | bigram_chi2_10000 | Unigrams + Bigrams with SelectKBest(chi2, k=10000) | (1, 2) | chi2 | 10000 | 0.3988 | 0.3858 | 0.3872 | 0.3906 | 0.0058 | 36717.3333 | 10000.0000 | 10,000 | 10,000 | 3.7029 |

## Task 5 experiments A-I (CV summary)

| target | experiment | mean_accuracy | mean_macro_precision | mean_macro_recall | mean_macro_f1 | mean_weighted_f1 | std_macro_f1 | mean_training_time | mean_n_features | mean_sparsity | mean_memory_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|
| priority | A | 0.4429 | 0.4004 | 0.3925 | 0.3851 | 0.4250 | 0.0087 | 0.4251 | 2761.0000 | 0.9879 | 2.6754 |
| priority | B | 0.4405 | 0.3996 | 0.3928 | 0.3867 | 0.4246 | 0.0102 | 0.5930 | 2766.0000 | 0.9861 | 4.5846 |
| priority | C | 0.4549 | 0.4197 | 0.4078 | 0.4040 | 0.4403 | 0.0028 | 0.9160 | 36717.3333 | 0.9982 | 5.3249 |
| priority | D | 0.4558 | 0.4210 | 0.4092 | 0.4057 | 0.4416 | 0.0023 | 1.3350 | 36722.3333 | 0.9980 | 8.5587 |
| priority | E | 0.4559 | 0.4076 | 0.3963 | 0.3803 | 0.4281 | 0.0011 | 0.8968 | 3000.0000 | 0.9966 | 0.8524 |
| priority | F | 0.4534 | 0.4032 | 0.3929 | 0.3755 | 0.4245 | 0.0045 | 0.9929 | 3005.0000 | 0.9949 | 1.8500 |
| priority | G | 0.4600 | 0.4204 | 0.4029 | 0.3906 | 0.4353 | 0.0058 | 0.8653 | 10000.0000 | 0.9976 | 1.9015 |
| priority | H | 0.4580 | 0.4174 | 0.4024 | 0.3916 | 0.4351 | 0.0048 | 1.3501 | 10005.0000 | 0.9971 | 3.4237 |
| priority | I | 0.3634 | 0.3337 | 0.3329 | 0.3180 | 0.3446 | 0.0098 | 0.1839 | 5.0000 | 0.0000 | 0.6306 |
| queue | A | 0.3765 | 0.3166 | 0.2906 | 0.2947 | 0.3546 | 0.0068 | 0.5421 | 2772.6667 | 0.9879 | 2.6755 |
| queue | B | 0.3763 | 0.3338 | 0.2830 | 0.2921 | 0.3558 | 0.0049 | 0.9111 | 2777.6667 | 0.9862 | 4.5846 |
| queue | C | 0.3935 | 0.4043 | 0.3000 | 0.3207 | 0.3765 | 0.0049 | 1.3432 | 36669.6667 | 0.9982 | 5.3240 |
| queue | D | 0.3940 | 0.3723 | 0.2899 | 0.3067 | 0.3757 | 0.0063 | 1.7287 | 36674.6667 | 0.9980 | 8.5575 |
| queue | E | 0.3703 | 0.2963 | 0.2975 | 0.2882 | 0.3398 | 0.0034 | 0.8673 | 3000.0000 | 0.9956 | 1.0869 |
| queue | F | 0.3620 | 0.3166 | 0.2654 | 0.2710 | 0.3385 | 0.0047 | 1.3599 | 3005.0000 | 0.9939 | 2.2017 |
| queue | G | 0.3910 | 0.3600 | 0.2991 | 0.3108 | 0.3640 | 0.0065 | 0.9664 | 10000.0000 | 0.9965 | 2.8085 |
| queue | H | 0.3867 | 0.3500 | 0.2807 | 0.2930 | 0.3635 | 0.0004 | 1.3948 | 10005.0000 | 0.9960 | 4.7841 |
| queue | I | 0.2012 | 0.0854 | 0.0994 | 0.0759 | 0.1574 | 0.0002 | 0.4067 | 5.0000 | 0.0000 | 0.6306 |

## Validation

- Matrix widths match the selected configuration: **PASS**
