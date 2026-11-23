# SmartTicket-NLP — Task 2: N-grams & Feature Selection Report

## 1. Objective

Evaluate the effect of N-gram expansion (Unigrams vs. Unigrams + Bigrams) and supervised Chi-square feature selection (`SelectKBest(chi2)`) on classification performance and feature dimensionality for both SmartTicket-NLP prediction targets:

- **Queue Classification** (`queue`, 10 support departments)
- **Priority Classification** (`priority`, 3 priority levels)

All experiments are conducted strictly on the corrected training dataset using group-aware cross-validation so that feature representation decisions are made without touching the held-out test set.

## 2. Dataset Description

- **Training Input:** `Data/Processed/train_Hadeel_english_corrected.csv.gz`
- **Test Dataset Usage:** Not accessed (strictly reserved for final evaluation).
- **Generated:** 2026-11-22 03:05:25
- **Environment:** Python 3.13.14; scikit-learn 1.7.2; scipy 1.18.1; numpy 2.5.5; pandas 3.0.1

| Metric | Value |
|---|---:|
| Training rows | 15497 |
| Unique `source_row_id` | 15497 |
| Unique `group_id` | 8303 |
| Missing/empty `processed_text` | 0 |
| Queue classes | 10 |
| Priority classes | 3 |

**Input Feature Column:** `processed_text` only. `group_id`, `source_row_id`, `queue`, and `priority` are never used as input features.

**Queue distribution (top/bottom):** Largest class is `Technical Support` (4561 tickets); smallest class is `General Inquiry` (214 tickets).

**Priority distribution:** `medium` (6277), `high` (6021), `low` (3199).

## 3. Experimental Methodology

Four feature configurations are compared under identical cross-validation folds and identical baseline classifier settings:

1. **Unigrams without Feature Selection** — `ngram_range=(1, 1)`
2. **Unigrams + Bigrams without Feature Selection** — `ngram_range=(1, 2)`
3. **Unigrams + Bigrams with `SelectKBest(chi2, k=3000)`** — `ngram_range=(1, 2)`, top 3,000 Chi-square features
4. **Unigrams + Bigrams with `SelectKBest(chi2, k=10000)`** — `ngram_range=(1, 2)`, top 10,000 Chi-square features

**Baseline Classifier (Feature Comparison Only):** `SGDClassifier(loss='hinge', alpha=1e-4, max_iter=1000, tol=1e-3, random_state=42)`. This linear SVM baseline is used solely to compare feature representations and is not the project's final model training stage.

## 4. TF-IDF Settings

Reused verbatim from Hadeel's Task 1 implementation (`Feature Engineering/TFIDF_Vectorization_Hadeel.py`):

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

- **Method:** Univariate Chi-square test via `sklearn.feature_selection.SelectKBest(score_func=chi2, k=...)`.
- **Compatibility:** TF-IDF weights are strictly non-negative, satisfying `chi2` input requirements.
- **Leakage Control:** `SelectKBest` is placed inside `sklearn.pipeline.Pipeline` immediately after `TfidfVectorizer` and before `SGDClassifier`, so feature scores are computed strictly from each training fold's TF-IDF matrix and training labels.

## 6. Cross-Validation Methodology

- **Splitter:** `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` grouped by `group_id`.
- **Target Separation:** Cross-validation is run separately for `queue` and `priority`.
- **Fold Consistency:** The exact same 3 folds are reused across all four configurations for a given target.
- **Pre-fitted Matrices Excluded:** Hadeel's pre-fitted full-train matrices in `Features/Hadeel/` are never used in CV; vectorization is fitted inside each training fold.
- **Primary Metric:** Macro F1 (appropriate for class imbalance, especially across the 10 `queue` classes), reported per fold along with Mean Macro F1, Standard Deviation (`ddof=0`), and feature count.

## 7. Results Tables

### Queue Classification (`queue` — 10 classes)

| Configuration | Fold 1 F1 | Fold 2 F1 | Fold 3 F1 | Mean Macro F1 | Std Dev | Mean Features (Min–Max) |
|---|---:|---:|---:|---:|---:|---:|
| Unigrams without Feature Selection | 0.2762 | 0.3036 | 0.2997 | **0.2932** | 0.0121 | 2766.7 (2760–2771) |
| Unigrams + Bigrams without Feature Selection | 0.3057 | 0.3187 | 0.3240 | **0.3162** | 0.0077 | 36717.3 (36509–37011) |
| Unigrams + Bigrams with SelectKBest(chi2, k=3000) | 0.2858 | 0.2971 | 0.3064 | **0.2964** | 0.0084 | 3000 |
| Unigrams + Bigrams with SelectKBest(chi2, k=10000) | 0.3026 | 0.3127 | 0.3179 | **0.3111** | 0.0063 | 10000 |

### Priority Classification (`priority` — 3 classes)

| Configuration | Fold 1 F1 | Fold 2 F1 | Fold 3 F1 | Mean Macro F1 | Std Dev | Mean Features (Min–Max) |
|---|---:|---:|---:|---:|---:|---:|
| Unigrams without Feature Selection | 0.3787 | 0.3989 | 0.4024 | **0.3933** | 0.0105 | 2769.0 (2744–2790) |
| Unigrams + Bigrams without Feature Selection | 0.4063 | 0.4205 | 0.4201 | **0.4156** | 0.0066 | 36667.0 (36309–37013) |
| Unigrams + Bigrams with SelectKBest(chi2, k=3000) | 0.3787 | 0.3743 | 0.3909 | **0.3813** | 0.0070 | 3000 |
| Unigrams + Bigrams with SelectKBest(chi2, k=10000) | 0.3834 | 0.4010 | 0.3971 | **0.3939** | 0.0076 | 10000 |

## 8. Queue Macro F1 Comparison

- **Best configuration:** `Unigrams + Bigrams without Feature Selection` with Mean Macro F1 = **0.3162** (± 0.0077) using ~36717 features.
- **Unigrams vs. Unigrams + Bigrams:** Adding bigrams changed Mean Macro F1 by **+0.0230** (0.2932 → 0.3162) while expanding the average fold vocabulary from ~2767 to ~36717 features.
- **SelectKBest(chi2, k=3000) vs. full Unigrams + Bigrams:** Changed Mean Macro F1 by **-0.0197** (0.3162 → 0.2964) with a **91.8%** dimensionality reduction.
- **SelectKBest(chi2, k=10000) vs. full Unigrams + Bigrams:** Changed Mean Macro F1 by **-0.0051** (0.3162 → 0.3111) with a **72.8%** dimensionality reduction.

## 9. Priority Macro F1 Comparison

- **Best configuration:** `Unigrams + Bigrams without Feature Selection` with Mean Macro F1 = **0.4156** (± 0.0066) using ~36667 features.
- **Unigrams vs. Unigrams + Bigrams:** Adding bigrams changed Mean Macro F1 by **+0.0223** (0.3933 → 0.4156) while expanding the average fold vocabulary from ~2769 to ~36667 features.
- **SelectKBest(chi2, k=3000) vs. full Unigrams + Bigrams:** Changed Mean Macro F1 by **-0.0343** (0.4156 → 0.3813) with a **91.8%** dimensionality reduction.
- **SelectKBest(chi2, k=10000) vs. full Unigrams + Bigrams:** Changed Mean Macro F1 by **-0.0218** (0.4156 → 0.3939) with a **72.7%** dimensionality reduction.

## 10. Data Leakage Validation

- **Checks passed:** 56 / 56
- Confirmed zero overlap in `group_id` between training and validation sets in every fold for both `queue` and `priority`.
- Confirmed zero overlap in `source_row_id` between training and validation sets in every fold.
- Confirmed every training ticket appears in exactly one validation fold.
- Confirmed `TfidfVectorizer`, `SelectKBest`, and `SGDClassifier` were fitted strictly inside each training fold via `Pipeline`.
- Confirmed `test_Hadeel_model_ready.csv` was never read or referenced.

## 11. Recommended Feature Configuration for Each Target

- **Queue Classification (`queue`):** `Unigrams + Bigrams without Feature Selection` (Mean Macro F1 = **0.3162**, Std = 0.0077, ~36717 features).
- **Priority Classification (`priority`):** `Unigrams + Bigrams without Feature Selection` (Mean Macro F1 = **0.4156**, Std = 0.0066, ~36667 features).

## 12. Limitations and Conclusions

- **Baseline-only comparison:** Scores were measured using a single untuned `SGDClassifier(loss='hinge')` baseline to isolate the impact of N-gram and `chi2` feature selection; final model performance may shift with hyperparameter tuning, class weighting, or alternative classifiers in the Model Training stage.
- **3-fold CV variance:** Using 3 group-stratified folds balances runtime and group preservation, though fold-to-fold variance can reflect uneven distribution of rare classes (such as `General Inquiry`).
- **Punctuation retention:** Because `token_pattern=r'\S+'` is inherited from Task 1, punctuation tokens remain in the candidate vocabulary unless filtered out by `SelectKBest(chi2)`.
- **Saved Task 2 Artifacts:**
  - `Features/Task2_FeatureSelection/cv_fold_results.csv`
  - `Features/Task2_FeatureSelection/cv_summary.csv`
  - `Features/Task2_FeatureSelection/experiment_config.json`
