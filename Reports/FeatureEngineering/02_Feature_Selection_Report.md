# SmartTicket-NLP — Task 2: N-grams & Feature Selection Report

## 1. Objective

Compare Unigrams vs. Unigrams + Bigrams and supervised Chi-square feature selection (`SelectKBest(chi2)`) separately for Queue (`queue`, 10 classes) and Priority (`priority`, 3 classes) using group-aware cross-validation on the training set only.

## 2. Dataset Description

- **Training Input:** `Rerun_Results/Data/Processed/train_Hadeel_english_corrected.csv.gz` (held-out test set not accessed)
- **Generated:** 2026-12-20 13:09:38 | **Environment:** Python 3.13.18, scikit-learn 1.9.1, scipy 1.18.1, numpy 2.5.3, pandas 3.0.5

| Metric | Value |
|---|---:|
| Training rows | 15497 |
| Unique `source_row_id` | 15497 |
| Unique `group_id` | 8303 |
| Missing/empty `processed_text` | 0 |
| Queue / Priority classes | 10 / 3 |

- **Input Feature:** `processed_text` only (`group_id`, `source_row_id`, `queue`, `priority` excluded).
- **Queue range:** `Technical Support` (4561) to `General Inquiry` (214). **Priority:** `medium` (6277), `high` (6021), `low` (3199).

## 3. Experimental Methodology

1. Unigrams without Feature Selection (`ngram_range=(1, 1)`)
2. Unigrams + Bigrams without Feature Selection (`ngram_range=(1, 2)`)
3. Unigrams + Bigrams with `SelectKBest(chi2, k=3000)`
4. Unigrams + Bigrams with `SelectKBest(chi2, k=10000)`

Experimental baseline classifier (feature comparison only, not final modeling): `SGDClassifier(loss='hinge', alpha=1e-4, max_iter=1000, tol=1e-3, random_state=42)`.

## 4. TF-IDF Settings

Reused verbatim from Hadeel's Task 1 implementation (`Feature Engineering/01_TFIDF_Vectorization_Hadeel.py`):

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

## 5. Feature Selection Implementation

- Univariate Chi-square (`SelectKBest(score_func=chi2, k=...)`) applied to non-negative TF-IDF weights inside `sklearn.pipeline.Pipeline` so feature selection is fitted strictly on each training fold.

## 6. Cross-Validation Methodology

- `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` grouped by `group_id`, generating separate target-specific three-fold splits for `queue` and `priority` (reused across all 4 configurations within each target; Queue and Priority do not share identical fold indices). Pre-fitted matrices in `Features/Hadeel/` are never used in CV. Evaluated via Macro F1 (per fold, mean, `ddof=0` std, feature count).

## 7. Results Tables

### Queue Classification (`queue` — 10 classes)

| Configuration | Fold 1 F1 | Fold 2 F1 | Fold 3 F1 | Mean Macro F1 | Std Dev | Mean Features (Min–Max) |
|---|---:|---:|---:|---:|---:|---:|
| Unigrams without Feature Selection | 0.2853 | 0.3030 | 0.2997 | **0.2960** | 0.0077 | 2772.7 (2766–2784) |
| Unigrams + Bigrams without Feature Selection | 0.3167 | 0.3286 | 0.3174 | **0.3209** | 0.0055 | 36670.0 (36453–36922) |
| Unigrams + Bigrams with SelectKBest(chi2, k=3000) | 0.2896 | 0.2932 | 0.2833 | **0.2887** | 0.0041 | 3000 |
| Unigrams + Bigrams with SelectKBest(chi2, k=10000) | 0.3114 | 0.3026 | 0.3193 | **0.3111** | 0.0068 | 10000 |

### Priority Classification (`priority` — 3 classes)

| Configuration | Fold 1 F1 | Fold 2 F1 | Fold 3 F1 | Mean Macro F1 | Std Dev | Mean Features (Min–Max) |
|---|---:|---:|---:|---:|---:|---:|
| Unigrams without Feature Selection | 0.3974 | 0.3794 | 0.3790 | **0.3853** | 0.0086 | 2761.0 (2747–2779) |
| Unigrams + Bigrams without Feature Selection | 0.4071 | 0.3989 | 0.4069 | **0.4043** | 0.0038 | 36718.0 (36612–36894) |
| Unigrams + Bigrams with SelectKBest(chi2, k=3000) | 0.3788 | 0.3803 | 0.3814 | **0.3802** | 0.0011 | 3000 |
| Unigrams + Bigrams with SelectKBest(chi2, k=10000) | 0.3988 | 0.3856 | 0.3874 | **0.3906** | 0.0058 | 10000 |

## 8. Queue Macro F1 Comparison

- **Best configuration:** `Unigrams + Bigrams without Feature Selection` with Mean Macro F1 = **0.3209** (± 0.0055) using ~36670 features.
- **Unigrams vs. Unigrams + Bigrams:** +0.0249 (0.2960 → 0.3209); features ~2773 → ~36670.
- **SelectKBest(chi2, k=3000) vs. full Unigrams + Bigrams:** -0.0322 (0.3209 → 0.2887); 91.8% feature reduction.
- **SelectKBest(chi2, k=10000) vs. full Unigrams + Bigrams:** -0.0098 (0.3209 → 0.3111); 72.7% feature reduction.

## 9. Priority Macro F1 Comparison

- **Best configuration:** `Unigrams + Bigrams without Feature Selection` with Mean Macro F1 = **0.4043** (± 0.0038) using ~36718 features.
- **Unigrams vs. Unigrams + Bigrams:** +0.0190 (0.3853 → 0.4043); features ~2761 → ~36718.
- **SelectKBest(chi2, k=3000) vs. full Unigrams + Bigrams:** -0.0241 (0.4043 → 0.3802); 91.8% feature reduction.
- **SelectKBest(chi2, k=10000) vs. full Unigrams + Bigrams:** -0.0137 (0.4043 → 0.3906); 72.8% feature reduction.

## 10. Data Leakage Validation

- **Checks passed:** 56 / 56
- Verified disjoint `group_id` and `source_row_id` per fold, exact single-fold validation coverage, fold-only `Pipeline` fitting, and zero access to `test_Hadeel_model_ready.csv`.

## 11. Recommended Feature Configuration for Each Target

- **Queue (`queue`):** `Unigrams + Bigrams without Feature Selection` (Mean Macro F1 = **0.3209**, Std = 0.0055, ~36670 features).
- **Priority (`priority`):** `Unigrams + Bigrams without Feature Selection` (Mean Macro F1 = **0.4043**, Std = 0.0038, ~36718 features).

## 12. Limitations and Conclusions

- Results reflect an untuned `SGDClassifier(loss='hinge')` feature-comparison baseline, 3-fold group-aware CV variance on rare classes, and Task 1's whitespace `token_pattern=r'\S+'`.
- Saved artifacts: `Rerun_Results/Features/Task2_FeatureSelection/cv_fold_results.csv`, `Rerun_Results/Features/Task2_FeatureSelection/cv_summary.csv`, `Rerun_Results/Features/Task2_FeatureSelection/experiment_config.json`.
