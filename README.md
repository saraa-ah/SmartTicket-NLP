# SmartTicket-NLP
## Smart Ticket Routing and Classification System

An academic Natural Language Processing (NLP) classification project for predicting customer support ticket **department (`queue`)** and **urgency (`priority`)** from ticket text. The repository contains experimentally evaluated machine learning pipelines, saved artifacts, validation manifests, and technical reports with documented limitations; it is not a production-ready system.

---

## 1. Project Overview

Customer support systems handle large volumes of tickets that must be routed to appropriate departments and assigned suitable priority levels. Manual triage can be slow and inconsistent.

SmartTicket-NLP implements and evaluates a reproducible NLP classification workflow for two independent targets:

- **Queue Classification (`queue`):** Multi-class prediction across 10 support departments.
- **Priority Classification (`priority`):** Multi-class prediction across 3 urgency levels (`low`, `medium`, `high`).

The project covers data preprocessing, exploratory data analysis (EDA), feature engineering, group-aware cross-validation, four-model comparison, and final held-out test evaluation.

### End-to-End Project Workflow

The project follows this sequence:

1. **Raw Dataset** — Load the original multilingual support-ticket dataset.
2. **Language Filtering (Sara)** — Detect languages and retain English candidates.
3. **Duplicate and Missing-Value Handling (Remas)** — Inspect duplicates and standardize missing values.
4. **Text Cleaning (Safa)** — Clean and normalize ticket subjects and bodies.
5. **NLP Data Preparation (Hadeel)** — Perform tokenization, stop-word handling, and lemmatization to prepare NLP-ready text.
6. **Additional Preprocessing and Validation (Hadeel)** — Perform German text correction, approved manual test-ticket exclusion, and final preprocessing validation.
7. **Exploratory Data Analysis (Raneem)** — Analyze the prepared dataset, target distributions, text characteristics, and label-conflict groups.
8. **Feature Engineering** — Build and evaluate TF-IDF and numerical features, then integrate the selected representations.
9. **Modeling** — Train and compare Logistic Regression, Linear SVM, Multinomial Naive Bayes, and Random Forest using group-aware cross-validation.
10. **Final Evaluation** — Evaluate the selected models on the held-out test set.

Pipeline integration and orchestration were coordinated by Hadeel. The application was developed collaboratively by all five team members, followed by final project documentation and presentation.

---

## 2. Dataset

The project starts from a multilingual support-ticket CSV dataset ([`Data/rowdata.csv`](Data/rowdata.csv)).

### Dataset Source

The original multilingual support-ticket dataset is **Customer IT Support - Ticket Dataset**, published on Kaggle by **Tobias Bueck**.

- **Platform:** Kaggle
- **Publisher:** Tobias Bueck
- **Dataset URL:** https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets
- **Original file:** `aa_dataset-tickets-multi-lang-5-2-50-version.csv`
- **Original dataset size:** 28,587 records and 16 columns.

The repository's `Data/rowdata.csv` is the raw dataset used as the starting point for this project.

The original dataset source is identified above. However, the original annotation guidelines and ground-truth decision rules are not available in the project materials. Therefore, the project preserves the supplied `queue` and `priority` labels rather than attempting to reinterpret them.

For licensing and reuse conditions, refer to the license information displayed on the original Kaggle dataset page. This README does not make an independent license claim.

### Dataset Dimensions

| Dataset Stage / Artifact | Records | Columns | Notes |
|---|---:|---:|---|
| Original raw dataset (`Data/rowdata.csv`) | 28,587 | 16 | Raw multilingual tickets |
| English candidate dataset (`Data/Processed/english_candidates_Sara.csv`) | 19,371 | 23 | 16 original + 7 traceability and language-detection columns |
| Training set (`Data/Processed/train_Hadeel_english_corrected.csv.gz`) | 15,497 | 31 | 80.00% group-aware split; German text corrected |
| Test set before manual exclusion (`Rerun_Results/Data/Processed/test_Hadeel_english_corrected.csv`) | 3,874 | 31 | 20.00% group-aware split; German text corrected |
| Manually excluded test record (`source_row_id = 9697`) | 1 | — | Approved manual exception after pair review |
| Final test set (`Data/Processed/test_Hadeel_model_ready.csv`) | 3,873 | 31 | Held-out evaluation set after manual exclusion |
| Final records used for modeling (Train + Final Test) | 19,370 | 31 | 15,497 training + 3,873 final test records |

### Original vs. Preprocessing-Generated Columns

- **Original dataset columns (16):** `subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, `tag_1`, `tag_2`, `tag_3`, `tag_4`, `tag_5`, `tag_6`, `tag_7`, `tag_8`.
- **Stage 1 — Language Filtering (+7 columns → 23 total):** `source_row_id`, `predicted_language`, `detection_confidence`, `english_confidence`, `language_filter_category`, `filter_reason`, `detection_evidence`.
- **Stage 3 — Text Cleaning (+3 columns → 26 total):** `cleaned_subject`, `cleaned_body`, `cleaned_text`.
- **Stage 4 — Dataset Preparation & NLP Processing (+5 columns → 31 total):** `tokens`, `lemmatized_text`, `processed_text`, `group_id`, `label_conflict_group`.

Post-resolution and audit-only columns (such as `answer`, `type`, `tag_1`–`tag_8`, `language`, `version`, identifiers, and grouping/conflict metadata) are excluded from model features.

### Dataset Preparation and Holdout Test Set Usage

The preprocessing portion of the overall project workflow runs seven sequential stages:

1. Language detection and English-language filtering using Lingua.
2. Duplicate and missing-value inspection and handling.
3. Text cleaning.
4. spaCy tokenization/lemmatization, near-duplicate grouping, and group-aware stratified 80/20 train/test splitting.
5. Reviewed German-to-English text correction.
6. Approved manual exclusion of one test record (`source_row_id = 9697`).
7. Final read-only preprocessing validation.

One test record (`source_row_id = 9697`) was manually excluded following review and approval ([`Reports/Preprocessing/Manual_Test_Exclusion_9697.md`](Reports/Preprocessing/Manual_Test_Exclusion_9697.md)). This was an explicitly documented manual exception rather than an automatic duplicate-removal rule or a change to the frozen Stage 4 grouping thresholds.

The held-out test set was excluded from:

- Classifier training.
- Feature transformation fitting (TF-IDF vectorization, numerical scaling, and Chi-square feature selection).
- Hyperparameter selection.
- Cross-validation-based model selection.

To maintain methodological transparency, the held-out test set was not completely untouched across every non-modeling stage. Documented activities involving the test set include: reviewed dictionary-based German text correction (60 test tickets updated alongside 240 training tickets), descriptive EDA summaries of label distributions and conflict counts (whereas text-length, vocabulary, and frequent-word analyses used training data only), cross-split similarity validation, transform-only application of training-fitted feature pipelines, and the approved manual exclusion of `source_row_id = 9697`. These documented preprocessing, audit, and transform-only steps are distinct from direct classifier training or hyperparameter-selection leakage. Final test scoring was executed only after cross-validation-based model selection was frozen in [`Models/Model_Comparison/cv_selection.json`](Models/Model_Comparison/cv_selection.json).

---

## 3. Project Structure

```text
SmartTicket-NLP/
│
├── Data/
│   ├── rowdata.csv
│   └── Processed/
│
├── Preprocessing/
│   ├── language_filtering_sara.py
│   ├── Duplicates_Missing_Remas.py
│   ├── Text_Cleaning_Safa.py
│   ├── Dataset_Preparation_Hadeel.py
│   ├── German_Text_Correction_Hadeel.py
│   ├── Exclude_Manual_Test_Ticket.py
│   └── Validate_Preprocessing_Hadeel.py
│
├── EDA/
│   ├── EDA_Raneem.py
│   └── Figures_Raneem/
│
├── Feature Engineering/
│   ├── 01_TFIDF_Vectorization_Hadeel.py
│   ├── 02_Ngrams_Feature_Selection_Sara.py
│   ├── 03_Additional_Feature_Engineering_Remas.py
│   ├── 04_Feature_Integration_Raneem.py
│   ├── 04_Imbalance_Validation.py
│   ├── 05_Feature_Evaluation_Safa.py
│   └── feature_transformers.py
│
├── Features/
│   ├── Hadeel/
│   ├── Remas/
│   ├── Safa/
│   ├── Sara/
│   └── Task2_FeatureSelection/
│
├── Models/
│   ├── Shared/
│   │   ├── 01_Create_CV_Splits.py
│   │   ├── queue_cv_splits.npz
│   │   ├── priority_cv_splits.npz
│   │   ├── cv_split_summary.csv
│   │   └── train_row_ids.csv
│   ├── Model_One/
│   ├── Model_Two/
│   ├── Model_Three/
│   ├── Random_Forest/
│   └── Model_Comparison/
│       ├── compare_models.py
│       ├── cv_comparison.csv
│       ├── selected_cv_fold_results.csv
│       ├── cv_selection.json
│       └── Model_Comparison_Report.md
│
├── Evaluation/
│   ├── evaluate_models.py
│   ├── test_comparison.csv
│   ├── evaluation_manifest.json
│   ├── artifact_validation.csv
│   └── Evaluation_Report.md
│
├── Reports/
│   ├── Preprocessing/
│   ├── EDA/
│   ├── FeatureEngineering/
│   ├── ClassImbalance/
│   └── Model_Pipeline/
│       └── model_pipeline.log
│
├── Rerun_Results/
│   ├── Data/
│   ├── EDA/
│   ├── Features/
│   └── Reports/
│
├── Archive/
│
├── run_preprocessing_pipeline.py
├── run_feature_engineering_pipeline.py
├── run_models_pipeline.py
├── run_unified_pipeline.py
├── requirements.txt
└── README.md
```

### Directory Roles

- **`Rerun_Results/`:** Working outputs for preprocessing, EDA, and feature engineering generated by the pipeline runners. It is an active part of the workflow and must not be deleted blindly.
- **`Models/`:** Canonical shared cross-validation splits, trained model artifacts, hyperparameter records, and cross-validation comparison outputs.
- **`Evaluation/`:** Canonical final held-out test evaluation script, comparison tables, per-class classification reports, confusion matrices, compatibility audit, and SHA-256 manifest.
- **`Archive/`:** Historical backups of earlier runs and archived preprocessing files.

---

## 4. Technologies and Libraries

Verified active runtime libraries used across repository Python scripts and pinned in [`requirements.txt`](requirements.txt):

- **Python** (validated runtime: `3.13.18`)
- **pandas** (`3.0.5`)
- **NumPy** (`2.5.3`)
- **SciPy** (`1.18.1`)
- **scikit-learn** (`1.9.1`)
- **Lingua** (`lingua-language-detector==2.2.0`)
- **spaCy** (`3.8.18`, with pinned English model `en-core-web-sm==3.8.0`)
- **Matplotlib** (`3.11.2`)
- **joblib** (`1.6.0`)
- **tabulate** (`0.10.0`, used by `EDA/EDA_Raneem.py` for Markdown table formatting)
- **threadpoolctl** (`3.7.0`, used by `Models/Model_One/train_logistic_regression_one_file.py` for thread-pool control)

### Main Techniques

- Language detection and English-only filtering
- Text cleaning, tokenization, lemmatization, and domain-aware stopword handling
- Near-duplicate grouping and group-aware stratified splitting
- TF-IDF vectorization (unigrams and unigrams + bigrams)
- Numerical text-attribute feature engineering and scaling
- Chi-square feature selection evaluation
- Target-specific stratified group-aware cross-validation
- Supervised multi-class classification and held-out evaluation

---

## 5. Preprocessing

The preprocessing stage prepares [`Data/rowdata.csv`](Data/rowdata.csv) for English-only NLP modeling while preserving traceability via `source_row_id`.

### Main Steps

- **Language Filtering (`language_filtering_sara.py`):** Uses Lingua to retain 19,371 `ENGLISH_CANDIDATE` rows (67.76%) and exclude 8,883 non-English and 333 uncertain detections. Adds 7 traceability and language-detection columns (16 → 23 columns).
- **Duplicates and Missing Values (`Duplicates_Missing_Remas.py`):** Checks for exact duplicates (0 detected) and standardizes missing/whitespace values while preserving row count (19,371 rows, 23 columns).
- **Text Cleaning (`Text_Cleaning_Safa.py`):** Performs case folding, `<br>` tag replacement, URL/email removal, escaped whitespace cleanup, and whitespace normalization while preserving anonymization placeholders (`<email>`, `<name>`, `<tel_num>`, `<acc_num>`) and key punctuation. Adds `cleaned_subject`, `cleaned_body`, and `cleaned_text` (23 → 26 columns).
- **Dataset Preparation (`Dataset_Preparation_Hadeel.py`):** Runs pretrained spaCy (`en_core_web_sm`) tokenization and lemmatization with protected domain/negation/urgency terms, constructs near-duplicate similarity groups (`group_id`) using three cosine thresholds (`W1_proc >= 0.70`, `W12_clean >= 0.70`, `C35_clean >= 0.70`), flags `label_conflict_group`, and performs a group-aware 80/20 split (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on joint `(queue, priority)` labels), producing 15,497 training rows and 3,874 test rows (26 → 31 columns).
- **German Text Correction (`German_Text_Correction_Hadeel.py`):** Applies 421 reviewed token-exact dictionary replacements across 106 distinct German/hybrid expressions affecting 300 tickets (240 training, 60 test) and resynchronizes derived spaCy columns without changing labels, groups, or split membership.
- **Manual Test Exclusion (`Exclude_Manual_Test_Ticket.py`):** Removes the approved manual exception `source_row_id = 9697` from the corrected test set (3,874 → 3,873 test rows), leaving the training set unchanged (15,497 rows).
- **Final Validation (`Validate_Preprocessing_Hadeel.py`):** Performs read-only integrity, schema, alignment, German-correction, and cross-split similarity checks (`42 PASS`, `1 WARNING`, `0 FAIL`).

---

## 6. Exploratory Data Analysis (EDA)

EDA ([`EDA/EDA_Raneem.py`](EDA/EDA_Raneem.py); report in [`Reports/EDA/Final_EDA_Report_Hadeel.md`](Reports/EDA/Final_EDA_Report_Hadeel.md)) examines the final 19,370-record modeling dataset. To avoid test-data influence on feature design, text-length, vocabulary, and frequent-word analyses use the **training set only (15,497 rows)**, whereas descriptive label-distribution and label-conflict summaries cover the combined modeling dataset (`19,370` rows in memory without modifying saved files).

The analysis covers:

- Department (`queue`) distribution (10 classes) and imbalance (`21.27:1`).
- Priority (`priority`) distribution (3 classes) and imbalance (`1.96:1`).
- Department-by-priority cross-tabulation.
- Training text-length distributions (median reduced from 59 to 40 whitespace tokens after preprocessing).
- Training vocabulary analysis (10,768 raw vs. 3,691 processed whitespace-token types).
- Training frequent-word distributions overall, by department, and by priority.
- Conflicting-label group analysis.

### Conflicting-Label Groups

Current preprocessing ([`Reports/Preprocessing/Dataset_Preparation_Hadeel.md`](Reports/Preprocessing/Dataset_Preparation_Hadeel.md)) and EDA ([`Reports/EDA/Final_EDA_Report_Hadeel.md`](Reports/EDA/Final_EDA_Report_Hadeel.md)) reports agree on the current observed label-conflict counts across Stage 4 similarity groups:

| Conflict Metric | Current Observed Count | Historical Stage 4 Reference (`Archive/`) |
|---|---:|---:|
| Total conflicting-label groups | 143 | 145 |
| Total affected tickets | 1,188 | 1,170 |
| Queue-only conflicting groups | 30 | 29 |
| Priority-only conflicting groups | 18 | 18 |
| Groups involving both targets | 95 | 98 |

- Exact identical texts carrying different labels: `0`.
- Original labels were kept unchanged because the dataset's original annotation guidelines are unavailable.
- The historical Stage 4 reference (`145` groups and `1,170` tickets, recorded in `Archive/Dataset_Preparation_Hadeel.md`) differs from the current observed preprocessing and EDA results (`143` groups and `1,188` tickets). This discrepancy remains unreconciled and its cause has not been established.

---

## 7. Feature Engineering

The feature engineering stage converts processed ticket text (`processed_text`) and ticket-length attributes into sparse feature representations and evaluates candidate feature setups prior to final model training.

### TF-IDF Vectorization (Task 1)

`01_TFIDF_Vectorization_Hadeel.py` evaluates unigram `(1, 1)` (`3,059` full-training features) and unigram + bigram `(1, 2)` (`47,713` full-training features) TF-IDF representations (`lowercase=False`, `token_pattern=\S+`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `norm="l2"`, `dtype=float32`). Vocabulary and IDF weights are learned from training data only.

### N-gram and Chi-square Feature Selection (Task 2)

`02_Ngrams_Feature_Selection_Sara.py` evaluates unigrams, unigrams + bigrams, and Chi-square selection (`SelectKBest(chi2)` with `k=3000` and `k=10000`) using group-aware 3-fold CV on the training set only. For text-only representations, full unigrams + bigrams without Chi-square selection (`bigram_no_fs`) achieved the highest Macro F1 for both targets.

### Additional Numerical Features (Task 3)

`03_Additional_Feature_Engineering_Remas.py` generates five numerical/binary features saved in `Features/Remas/extra_features_train.csv` and `Features/Remas/extra_features_test.csv`:

- `word_count`
- `char_count`
- `subject_length`
- `body_length`
- `has_subject`

### Feature Integration and Scaling (Task 4 & Modeling Scaling)

`04_Feature_Integration_Raneem.py` validates Tasks 1–3 and integrates sparse TF-IDF matrices with scaled numerical features using `StandardScaler` fitted on training data only.

During final model training:

- **Queue** uses unigram + bigram TF-IDF features only (`47,713` full-training features; no numerical scaler).
- **Priority** uses unigram + bigram TF-IDF plus the five numerical features (`47,718` full-training features):
  - **Logistic Regression, Linear SVM, and Random Forest** scale the five numerical features with `StandardScaler`.
  - **Multinomial Naive Bayes** scales the five numerical features with clipped `MinMaxScaler` (`MinMaxScaler(feature_range=(0, 1), clip=True)`) to guarantee non-negative feature values required by `MultinomialNB`.

### Feature Evaluation Baseline vs. Final Modeling (Task 5)

`05_Feature_Evaluation_Safa.py` ([`Reports/FeatureEngineering/05_Feature_Evaluation_Report.md`](Reports/FeatureEngineering/05_Feature_Evaluation_Report.md)) compares nine feature configurations (Experiments A–I) per target using a fixed **`SGDClassifier` baseline** (`loss='hinge'`, `alpha=0.0001`, `max_iter=1000`, `tol=0.001`, `random_state=42`) under 3-fold `StratifiedGroupKFold`. This `SGDClassifier` was used strictly to select feature configurations—not as a candidate in the final four-model comparison:

| Target | Task 5 Experiment | Selected Feature Configuration | Full-Training Feature Count | Task 5 SGD Baseline CV Macro F1 |
|---|---|---|---:|---:|
| Queue | Experiment C | Unigrams + Bigrams TF-IDF without numerical features | 47,713 | 0.320929 (± 0.005462) |
| Priority | Experiment D | Unigrams + Bigrams TF-IDF with five numerical features | 47,718 | 0.407504 (± 0.001068) |

Final model training scripts do **not** run cross-validation on pre-fitted full-training matrices from `Features/Safa/`; instead, they load `processed_text`, aligned numerical features from `Features/Remas/extra_features_train.csv` (for Priority), target labels, and the saved target-specific CV splits, fitting TF-IDF and numerical scalers independently inside each training fold.

---

## 8. Model Training and Selection

The modeling stage evaluates four supervised machine learning model families for both targets using the feature configurations selected in Task 5:

- **Logistic Regression** (`Models/Model_One/train_logistic_regression_one_file.py`, `class_weight='balanced'`)
- **Linear Support Vector Machine (Linear SVM)** (`Models/Model_Two/train_linear_svm_one_file.py`, `LinearSVC`, `class_weight='balanced'`)
- **Multinomial Naive Bayes** (`Models/Model_Three/train_multinomial_nb.py`, `MultinomialNB`, clipped `MinMaxScaler` for Priority)
- **Random Forest** (`Models/Random_Forest/train_random_forest.py`, `RandomForestClassifier`, `class_weight='balanced'`)

### Target-Specific Shared Group-Aware Cross-Validation

Cross-validation partitions are generated once by [`Models/Shared/01_Create_CV_Splits.py`](Models/Shared/01_Create_CV_Splits.py) from the training set only (`15,497` rows, `8,303` groups) using `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` grouped by `group_id`, and saved separately to [`Models/Shared/queue_cv_splits.npz`](Models/Shared/queue_cv_splits.npz) and [`Models/Shared/priority_cv_splits.npz`](Models/Shared/priority_cv_splits.npz).

For each prediction target, three stratified group-aware cross-validation folds were generated separately and reused across all four model families to ensure fair model comparison.

Queue and Priority have distinct target-specific fold indices (they do not use identical fold indices across targets), while all four model families evaluate on the exact same three saved folds within each target (`10,331 / 5,166`, `10,331 / 5,166`, and `10,332 / 5,165` train/validation rows per fold, with zero group overlap).

### Cross-Validation Comparison Results

Model selection is based strictly on mean cross-validation Macro F1 across the three folds (tie-breaker: lower population standard deviation, `ddof=0`), compiled by [`Models/Model_Comparison/compare_models.py`](Models/Model_Comparison/compare_models.py) into [`Models/Model_Comparison/cv_comparison.csv`](Models/Model_Comparison/cv_comparison.csv) and frozen in [`Models/Model_Comparison/cv_selection.json`](Models/Model_Comparison/cv_selection.json) before held-out test evaluation.

| Target | Model | Selected Config | Accuracy | Macro Precision | Macro Recall | CV Macro F1 | Macro F1 Std | Selected |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| Queue | Linear SVM | `C=1.0` | 0.380525 | 0.359823 | 0.325156 | **0.335497** | 0.011190 | **Yes** |
| Queue | Logistic Regression | `C=10.0` | 0.389559 | 0.387721 | 0.318435 | 0.333796 | 0.008936 | No |
| Queue | Random Forest | `config_id=2, n_estimators=100, max_depth=None, min_samples_leaf=1` | 0.401110 | 0.416575 | 0.310197 | 0.322917 | 0.000518 | No |
| Queue | Multinomial Naive Bayes | `alpha=0.01, prior_mode=uniform` | 0.378073 | 0.318104 | 0.311606 | 0.307357 | 0.003998 | No |
| Priority | Logistic Regression | `C=1.0` | 0.444731 | 0.423971 | 0.424866 | **0.424202** | 0.002203 | **Yes** |
| Priority | Multinomial Naive Bayes | `alpha=0.01, prior_mode=uniform` | 0.449120 | 0.422876 | 0.421577 | 0.421549 | 0.003260 | No |
| Priority | Linear SVM | `C=1.0` | 0.451636 | 0.423644 | 0.419757 | 0.420362 | 0.001646 | No |
| Priority | Random Forest | `config_id=1, n_estimators=60, max_depth=None, min_samples_leaf=1` | 0.464283 | 0.433484 | 0.419416 | 0.417083 | 0.005992 | No |

#### Selected Models (Frozen by CV)

| Target | Selected Model | CV Macro F1 | Standard Deviation |
|---|---|---:|---:|
| Queue | Linear SVM | 0.335497 | 0.011190 |
| Priority | Logistic Regression | 0.424202 | 0.002203 |

---

## 9. Model Evaluation

In the recorded final pipeline run, after CV-based model selection was frozen, all eight saved final models (fitted on the full 15,497-record training set) were evaluated on the 3,873 held-out test records by [`Evaluation/evaluate_models.py`](Evaluation/evaluate_models.py). Outputs are saved in [`Evaluation/test_comparison.csv`](Evaluation/test_comparison.csv), [`Evaluation/evaluation_manifest.json`](Evaluation/evaluation_manifest.json), and [`Evaluation/Evaluation_Report.md`](Evaluation/Evaluation_Report.md).

The evaluation reports:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Per-class classification reports (`queue_classification_report.csv`, `priority_classification_report.csv`)
- Confusion matrices (`queue_confusion_matrix.csv/.png`, `priority_confusion_matrix.csv/.png`)

### Held-Out Test Results (`n = 3,873`)

| Target | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|
| Queue | Linear SVM | 0.393752 | 0.371787 | 0.345277 | 0.353764 | 0.392957 |
| Queue | Random Forest | 0.418280 | 0.526364 | 0.332075 | 0.351212 | 0.404033 |
| Queue | Logistic Regression | 0.396075 | 0.394617 | 0.335337 | 0.349929 | 0.394410 |
| Queue | Multinomial Naive Bayes | 0.383424 | 0.343689 | 0.328771 | 0.328233 | 0.383688 |
| Priority | Logistic Regression | 0.451846 | 0.433631 | 0.435488 | 0.433717 | 0.454918 |
| Priority | Random Forest | 0.475084 | 0.450007 | 0.431416 | 0.431500 | 0.463668 |
| Priority | Linear SVM | 0.455719 | 0.427536 | 0.426024 | 0.426388 | 0.453237 |
| Priority | Multinomial Naive Bayes | 0.444875 | 0.420658 | 0.421055 | 0.420576 | 0.443464 |

The CV-selected models (also achieving the highest observed test Macro F1 for their respective targets) are:

- **Queue — Linear SVM:** CV Macro F1 `0.335497`, Test Accuracy `0.393752`, Test Macro F1 `0.353764`.
- **Priority — Logistic Regression:** CV Macro F1 `0.424202`, Test Accuracy `0.451846`, Test Macro F1 `0.433717`.

Held-out test results are reported strictly for final descriptive evaluation and were not used to select models or tune hyperparameters.

---

## 10. Class Imbalance

The dataset exhibits strong class imbalance for Queue classification and mild imbalance for Priority classification (computed on the final 19,370-record modeling dataset in [`Reports/EDA/Final_EDA_Report_Hadeel.md`](Reports/EDA/Final_EDA_Report_Hadeel.md)):

| Target | Number of Classes | Majority Class | Minority Class | Imbalance Ratio |
|---|---:|---|---|---:|
| Queue | 10 | Technical Support (5,701; 29.43%) | General Inquiry (268; 1.38%) | 21.27:1 |
| Priority | 3 | medium (7,849; 40.52%) | low (3,996; 20.63%) | 1.96:1 |

Macro F1 is used as the primary model-selection and evaluation metric because it weights every class equally, whereas Accuracy and Weighted F1 can be dominated by majority classes. Logistic Regression, Linear SVM, and Random Forest use `class_weight='balanced'`; Multinomial Naive Bayes uses uniform class priors (`fit_prior=False`) in its selected configurations.

---

## 11. Reproducibility and Runtime Environment

The final project environment is defined by the root [`requirements.txt`](requirements.txt) and recorded in [`Evaluation/evaluation_manifest.json`](Evaluation/evaluation_manifest.json) and [`Reports/Model_Pipeline/model_pipeline.log`](Reports/Model_Pipeline/model_pipeline.log).

### Verified Final Runtime Environment

- **Python:** `3.13.18`
- **scikit-learn:** `1.9.1`
- **NumPy:** `2.5.3`
- **pandas:** `3.0.5`
- **SciPy:** `1.18.1`
- **joblib:** `1.6.0`
- **threadpoolctl:** `3.7.0`

Additional packages pinned in root [`requirements.txt`](requirements.txt): `matplotlib==3.11.2`, `spacy==3.8.18`, `en-core-web-sm==3.8.0` (direct wheel dependency), `lingua-language-detector==2.2.0`, and `tabulate==0.10.0`. Use the root `requirements.txt` as the authoritative environment specification.

### Environment Setup

Ensure **Python 3.13** (validated runtime: `3.13.18`) is selected before creating the virtual environment (for example, confirm `python --version` reports `3.13.x`, or invoke the Python 3.13 interpreter explicitly).

Create and activate a virtual environment from the repository root:

**On Windows (PowerShell):**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

*(In Windows Command Prompt, activate with `.venv\Scripts\activate.bat`.)*

**On Linux or WSL:**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Install all pinned dependencies (including the `en_core_web_sm` spaCy wheel) using `python -m pip` to avoid interpreter ambiguity:

```bash
python -m pip install -r requirements.txt
```

### Pipeline Scripts and Execution Safeguards

The repository provides four root pipeline runners:

- **`run_preprocessing_pipeline.py`:** Runs all 7 preprocessing scripts in sequence, writing working outputs to `Rerun_Results/` without deleting existing files.
- **`run_feature_engineering_pipeline.py`:** Runs the 6 feature-engineering scripts in sequence from `Rerun_Results/` inputs (creating and cleaning up a temporary compatibility alias for `04_Feature_Integration.py` during Task 5).
- **`run_models_pipeline.py`:** Archives existing canonical targets into `Archive/model_pipeline_backups/<timestamp>/`, promotes approved `Rerun_Results/` data and feature directories into `Data/Processed/` and `Features/`, generates target-specific CV splits, trains all four model families, runs CV comparison, and executes final held-out test evaluation.
- **`run_unified_pipeline.py`:** Executes Preprocessing → EDA → Feature Engineering → Model Training & CV Comparison → Final Held-Out Evaluation in sequence, synchronizing reports and EDA figures while archiving replaced files.

> **Platform requirement:** All four root pipeline runner scripts enforce `os.name == "posix"` and an active virtual environment; therefore, full pipeline execution through these runners must be performed in **Linux or WSL** with an activated virtual environment rather than Windows PowerShell.

**Running individual stages or the unified pipeline (Linux/WSL with active venv):**

```bash
python run_preprocessing_pipeline.py
python run_feature_engineering_pipeline.py
python run_models_pipeline.py
python run_unified_pipeline.py
```

**Overwrite Safeguards and Fresh Reruns:**

- `run_unified_pipeline.py` stops automatically if expected preprocessing outputs already exist in `Rerun_Results/` to prevent silently reusing or overwriting prior run outputs.
- Do **not** delete existing datasets, `Rerun_Results/`, `Models/`, `Evaluation/`, or `Archive/` folders in place.
- To perform a fresh end-to-end rerun safely, clone or copy the repository into a **separate working copy** so canonical artifacts and historical backups remain intact.

**Recorded Execution History:**

- [`Reports/Model_Pipeline/model_pipeline.log`](Reports/Model_Pipeline/model_pipeline.log) records a completed model-training, CV comparison, and held-out test evaluation run (Python `3.13.18` in WSL/Linux, 8/8 `MATCHED_VERSION` evaluations, exit code `0`).
- Preprocessing, EDA, and feature-engineering reports under `Reports/` and `Rerun_Results/Reports/` document completed stage runs with matching schemas and metrics. (No `unified_pipeline.log` is committed in `Reports/Model_Pipeline/`.)

---

## 12. Validation and Data Integrity

### Evidence Recorded in Project Reports and Manifests

- **Train/test overlap (`Evaluation/evaluation_manifest.json`, `Reports/EDA/Final_Preprocessing_Validation_Hadeel.md`):** `source_row_id` overlap = `0`, `group_id` overlap = `0`, exact `processed_text` overlap = `0` (`cleaned_text` and `cleaned_body` exact cross-split duplicates = `0` in `Reports/Preprocessing/Validate_Preprocessing_Hadeel.md`).
- **Shared CV group separation (`Models/Shared/cv_split_summary.csv`, `Models/Model_Comparison/shared_split_audit.csv`):** All 6 target/fold partitions (3 Queue, 3 Priority) passed with `0` group overlap, `0` row overlap, full validation coverage, and complete class presence.
- **Model artifact compatibility (`Evaluation/evaluation_manifest.json`, `Evaluation/artifact_validation.csv`):** All 8 serialized `.joblib` models loaded with `MATCHED_VERSION` (`scikit-learn 1.9.1`), `feature_order_match = true`, `text_max_abs_delta = 0.0`, and `0` failures.
- **SHA-256 fingerprints:** Recorded across `Evaluation/evaluation_manifest.json`, `Models/Model_Comparison/cv_selection.json`, `Reports/Preprocessing/language_filtering_report.md`, and `Reports/Preprocessing/Manual_Test_Exclusion_9697.md`.
- **Documented residual similarity warning (`Reports/Preprocessing/Validate_Preprocessing_Hadeel.md`):** Validation completed with `42 PASS`, `1 WARNING`, `0 FAIL`. Cross-split screening at cosine ≥ 0.90 flagged `0 / 3,873` test tickets on `cleaned_text` `(1, 2)` and `0 / 3,873` on `processed_text` `(1, 1)`, but raised a **WARNING** on `cleaned_body` `(1, 2)` TF-IDF cosine ≥ 0.90 for **2 of 3,873 test tickets** (`test ID 6143` vs. `train ID 1498`, cosine `1.0`; `test ID 22756` vs. `train ID 27276`, cosine `1.0`). As documented in the validation report, this similarity score is a heuristic review warning and does **not** establish confirmed data leakage.

### Checks Independently Verified During Documentation Audit

Read-only verification checks executed directly against repository files (without rerunning training pipelines or modifying manifests):

- Verified exact row counts and column schemas for `Data/rowdata.csv` (`28,587 × 16`), `Data/Processed/english_candidates_Sara.csv` (`19,371 × 23`), `Data/Processed/train_Hadeel_english_corrected.csv.gz` (`15,497 × 31`), `Rerun_Results/Data/Processed/test_Hadeel_english_corrected.csv` (`3,874 × 31`), and `Data/Processed/test_Hadeel_model_ready.csv` (`3,873 × 31`).
- Verified `0` train/test overlap on `source_row_id`, `group_id`, and `processed_text`, and confirmed `source_row_id = 9697` is absent from `Data/Processed/test_Hadeel_model_ready.csv`.
- Verified `Models/Shared/queue_cv_splits.npz` and `Models/Shared/priority_cv_splits.npz`: Queue and Priority fold indices are distinct, and all 6 target/fold partitions have `0` group overlap and `0` row overlap.
- Verified SHA-256 digests against saved manifests: `Data/rowdata.csv`, `Data/Processed/train_Hadeel_english_corrected.csv.gz`, and all 8 serialized `.joblib` model artifacts matched exact raw-byte SHA-256 digests; `test_id_order_sha256` matched; all text CSV/JSON inputs tracked in `evaluation_manifest.json` (4 files) and `cv_selection.json` (13 files) matched their recorded SHA-256 digests only after LF line-ending normalization on this Windows CRLF checkout (reflecting the WSL/Linux LF environment used when manifests were generated). **Line-ending limitation:** [`Evaluation/evaluate_models.py`](Evaluation/evaluate_models.py) (`sha()` and `frozen_inputs()`, lines 72–73 and 419–428) compares raw-byte SHA-256 digests without line-ending normalization; therefore, LF-normalized text matches during this documentation audit do **not** guarantee that `evaluate_models.py` will accept a Windows CRLF checkout.

---

## 13. Scientific Limitations

SmartTicket-NLP is an academic NLP classification study with experimentally evaluated baseline and classical ML models, and its results must be interpreted in light of the following limitations:

- **Severe Queue class imbalance:** Queue spans 10 classes with a `21.27:1` majority-to-minority ratio (and a smallest `(queue, priority)` test cell of 8 records). Minority classes exhibit low test F1 across all four models (e.g., mean test F1 of `0.1454` for `Sales and Pre-Sales` and `0.1767` for `General Inquiry` in [`Evaluation/Evaluation_Report.md`](Evaluation/Evaluation_Report.md)).
- **Limited model generalization:** Best held-out test Macro F1 remains modest (`0.353764` for Queue Linear SVM; `0.433717` for Priority Logistic Regression). Potential contributing factors include class overlap, label noise, and limited discriminative capacity of bag-of-n-grams linear and tree models, although the aggregate metrics alone do not isolate or prove their individual causal effects.
- **Three-fold cross-validation limitations:** Using only 3 CV folds makes fold standard deviations descriptive rather than statistically significant confidence intervals. Reusing the same 3 folds for hyperparameter tuning and model selection can introduce mild optimistic bias, and candidate hyperparameter grids differed across model families.
- **Logistic Regression overfitting:** Diagnostic train-vs-validation fold checks in [`Models/Model_One/reports/Model_One_Report.md`](Models/Model_One/reports/Model_One_Report.md) documented large Macro F1 overfitting gaps for the selected Logistic Regression settings: **66.11 percentage points** for Queue (`C=10.0`: `99.49%` training vs. `33.38%` validation) and **49.71 percentage points** for Priority (`C=1.0`: `92.13%` training vs. `42.42%` validation).
- **Residual near-duplicate similarity warning:** While exact cross-split duplicates and frozen Stage 4 grouping links (`>= 0.70`) were prevented from crossing train/test, independent `cleaned_body` `(1, 2)`-gram screening flagged 2 of 3,873 test tickets at cosine `>= 0.90`. This remains an open heuristic review warning (not confirmed leakage), and lexical checks cannot rule out semantic paraphrases.
- **Unreconciled historical label-conflict discrepancy:** Current preprocessing and EDA reports agree on `143` conflicting-label groups (`1,188` tickets), whereas an archived Stage 4 reference reported `145` groups (`1,170` tickets). The cause of this historical discrepancy has not been established, and unresolved label disagreements within similar-ticket groups may introduce ambiguity into both training and evaluation.

---

## 14. Dataset Reference

Bueck, T. *Customer IT Support - Ticket Dataset*. Kaggle.  
https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets

---

## 15. Project Status

The following academic project stages have been completed and archived in the repository:

- Dataset preprocessing and validation.
- Exploratory Data Analysis.
- Feature engineering, integration, and `SGDClassifier` feature evaluation.
- Shared target-specific group-aware CV split creation.
- Four-model training and cross-validation comparison.
- Final held-out test evaluation and artifact compatibility verification.
- Technical reporting and documentation.

The repository includes the pipeline scripts, generated reports, feature artifacts, trained models, evaluation outputs, and validation manifests.

---

**SmartTicket-NLP — Academic Natural Language Processing Course Project**
