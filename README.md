# SmartTicket-NLP
## Smart Ticket Routing and Classification System

An NLP-based system for automatically classifying customer support tickets by **department (queue)** and **priority**. The project aims to support efficient ticket routing by analyzing ticket text and predicting the appropriate destination and urgency level.

---

## 1. Project Overview

Customer support systems receive large volumes of tickets that must be directed to the appropriate departments and assigned suitable priority levels. Manually handling this process can be time-consuming and inconsistent.

SmartTicket-NLP applies Natural Language Processing and machine learning techniques to ticket data to build classification models for:

- **Queue Classification:** Predicting the department responsible for handling a ticket.
- **Priority Classification:** Predicting the priority level of a ticket.

The project follows a structured pipeline covering data preprocessing, exploratory data analysis, feature engineering, model training, and evaluation.

## 2. Dataset

The project uses a multilingual support-ticket dataset.

| Description | Value |
|---|---:|
| Original dataset records | 28,587 |
| Initial features | 23 |
| English candidate records | 19,371 |
| Final records used for modeling | 19,370 |
| Training records | 15,497 |
| Test records | 3,873 |

### Dataset Preparation

The preprocessing workflow includes:

1. Language detection and English-language filtering using Lingua.
2. Duplicate and missing-value handling.
3. Text cleaning.
4. Dataset preparation and group-aware train/test splitting.
5. German text correction.
6. An approved manual exclusion from the test set.
7. Final preprocessing validation.

One test record (`source_row_id = 9697`) was manually excluded following review and approval. This was a documented manual decision, not an automatic duplicate-removal rule.

The final train/test split preserves group separation to reduce the risk of related tickets appearing in both sets.

## 3. Project Structure

```text
SmartTicket-NLP/
│
├── Data/
│   ├── Processed/
│   └── ...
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
│   └── EDA_Raneem.py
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
│   ├── Model_Comparison/
│   ├── Model_One/
│   ├── Model_Two/
│   ├── Model_Three/
│   ├── Random_Forest/
│   └── Shared/
│
├── Evaluation/
│
├── Reports/
│   ├── Preprocessing/
│   ├── EDA/
│   ├── FeatureEngineering/
│   └── ClassImbalance/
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

**Note:** `Rerun_Results/` contains working data, feature artifacts, and reports used by the project pipelines. It is part of the workflow and should not be deleted blindly. `Archive/` stores backups of previous runs.

## 4. Technologies and Libraries

The project uses:

- Python
- pandas and NumPy
- scikit-learn
- Lingua
- spaCy
- NLTK
- SciPy
- Matplotlib and Seaborn

### Main Techniques

- Language detection
- Text cleaning and preprocessing
- TF-IDF vectorization
- Unigram and bigram features
- Numerical feature engineering
- Feature selection
- Group-aware splitting
- Cross-validation
- Supervised machine learning classification

## 5. Preprocessing

The preprocessing stage prepares the original dataset for NLP tasks.

### Main Steps

**Language Filtering**

Lingua is used to identify English-language tickets and filter the dataset for the English-only pipeline. Uncertain detections are excluded from the automatic English-only workflow.

**Duplicates and Missing Values**

Duplicate records and missing values are inspected and handled while preserving the required dataset structure.

**Text Cleaning**

Ticket text is cleaned while preserving the information required for subsequent NLP processing.

**Dataset Preparation**

The processed dataset is prepared for modeling and split into training and testing sets using group-aware splitting.

**German Text Correction**

The correction stage addresses identified German-text issues in the dataset.

**Manual Test Exclusion**

The approved exclusion of `source_row_id = 9697` is documented separately to preserve traceability.

**Final Validation**

The final preprocessing outputs are checked before proceeding to EDA, feature engineering, and model development.

## 6. Exploratory Data Analysis (EDA)

EDA is used to understand the characteristics and distribution of the processed ticket dataset.

The analysis includes:

- Department distribution.
- Priority distribution.
- Department and priority relationships.
- Text-length analysis.
- Frequent-word analysis.
- Vocabulary analysis.
- Class distribution and imbalance inspection.

The generated figures and findings are documented in the EDA reports.

## 7. Feature Engineering

The feature engineering stage converts ticket text and selected ticket attributes into numerical representations suitable for machine learning.

### TF-IDF Vectorization

TF-IDF is used to represent ticket text numerically.

The project evaluates:

- Unigrams.
- Unigrams and bigrams.

The vocabulary is learned from training data only to avoid test-data leakage.

### N-gram Feature Selection

Different feature-selection configurations are evaluated using cross-validation.

The best-performing configuration for both classification targets was:

`bigram_no_fs`

### Additional Numerical Features

The following numerical and binary features are generated:

- `word_count`
- `char_count`
- `subject_length`
- `body_length`
- `has_subject`

### Feature Integration

Text-based and numerical features are integrated into the final feature representations. Scaling is fitted using training data only.

### Feature Evaluation

Feature configurations are compared using cross-validation and Macro F1 to determine the most suitable feature setup for each target.

### Selected Feature Configurations

| Target | Selected Configuration |
|---|---|
| Queue | Unigrams + Bigrams without numerical features |
| Priority | Unigrams + Bigrams with numerical features |

## 8. Model Training and Selection

The project evaluates multiple supervised machine learning algorithms for both classification targets.

### Models

- Logistic Regression
- Linear Support Vector Machine (Linear SVM)
- Multinomial Naive Bayes
- Random Forest

Model selection is based on cross-validation Macro F1, rather than selecting a model using the held-out test results.

### Cross-validation Results

| Target | Selected Model | CV Macro F1 | Standard Deviation |
|---|---|---:|---:|
| Queue | Linear SVM | 0.335497 | 0.011190 |
| Priority | Logistic Regression | 0.424202 | 0.002203 |

## 9. Model Evaluation

The final models are evaluated on the held-out test set.

The evaluation includes:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Confusion matrices
- Classification reports

### Test Results

| Target | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|
| Queue | Logistic Regression | 0.396075 | 0.394617 | 0.335337 | 0.349929 | 0.394410 |
| Queue | Linear SVM | 0.393752 | 0.371787 | 0.345277 | 0.353764 | 0.392957 |
| Queue | Multinomial NB | 0.383424 | 0.343689 | 0.328771 | 0.328233 | 0.383688 |
| Queue | Random Forest | 0.418280 | 0.526364 | 0.332075 | 0.351212 | 0.404033 |
| Priority | Logistic Regression | 0.451846 | 0.433631 | 0.435488 | 0.433717 | 0.454918 |
| Priority | Random Forest | 0.475084 | 0.450007 | 0.431416 | 0.431500 | 0.463668 |
| Priority | Linear SVM | 0.455719 | 0.427536 | 0.426024 | 0.426388 | 0.453237 |
| Priority | Multinomial NB | 0.444875 | 0.420658 | 0.421055 | 0.420576 | 0.443464 |

The selected models based on cross-validation are:

- **Queue:** Linear SVM.
- **Priority:** Logistic Regression.

The test results are reported separately and are not used to select the models.

## 10. Class Imbalance

The dataset contains imbalanced target classes, particularly for queue classification.

| Target | Number of Classes | Imbalance Ratio |
|---|---:|---:|
| Queue | 10 | 21.27:1 |
| Priority | 3 | 1.96:1 |

Macro F1 is therefore an important evaluation metric because it gives equal importance to each class, rather than allowing majority classes to dominate the overall score.

## 11. Reproducibility and Runtime Environment

The project uses a pinned Python environment to support reproducibility.

The validated runtime environment includes:

- Python 3.13.18
- scikit-learn 1.9.1
- NumPy 2.5.3
- pandas 3.0.5
- SciPy 1.18.1

The complete dependency list is available in `requirements.txt`.

### Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\activate
```

On Linux or WSL:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the Project

The project provides separate pipeline scripts:

**Preprocessing:**

```bash
python run_preprocessing_pipeline.py
```

**Feature Engineering:**

```bash
python run_feature_engineering_pipeline.py
```

**Model Training and Evaluation:**

```bash
python run_models_pipeline.py
```

**Complete Unified Pipeline:**

```bash
python run_unified_pipeline.py
```

The unified pipeline executes the main stages in sequence.

**Important:** The unified runner checks whether previous preprocessing outputs already exist in `Rerun_Results/`. If they exist, it stops to prevent accidental reuse or overwriting of previous outputs. Before starting a fresh full run, use a separate backup and ensure the expected working outputs are not already present. Do not delete project data or backups without checking their contents.

The project has already completed a successful full pipeline run. Existing generated results and reports are included in the project structure.

## 12. Validation and Data Integrity

Several validation steps are used throughout the workflow to support reliable processing and evaluation.

These include:

- Checking required columns and data integrity.
- Validating preprocessing outputs.
- Checking train/test group separation.
- Checking for overlap between training and testing records.
- Validating feature alignment.
- Verifying feature order.
- Checking model and evaluation artifacts.
- Verifying evaluation manifest hashes against the corresponding files.

The final evaluation manifest reports eight artifacts with `MATCHED_VERSION` status and no validation failures.

## 13. Notes and Limitations

Queue classification is more challenging than priority classification because the queue target contains more classes and a substantially higher imbalance ratio.

The EDA report also documents a discrepancy between current and historical label-conflict group counts. The discrepancy is retained as an item requiring further investigation; it is not treated as resolved.

Model performance should be interpreted in light of class imbalance and the distinction between cross-validation results and held-out test results.

## 14. Project Status

The following stages have been completed:

- Dataset preprocessing.
- Exploratory Data Analysis.
- Feature engineering.
- Feature integration and evaluation.
- Model training and comparison.
- Final held-out test evaluation.
- Evaluation artifact validation.
- Documentation and reporting.

The project includes the generated reports, feature artifacts, model results, evaluation outputs, and pipeline scripts.

---

**SmartTicket-NLP — Natural Language Processing Course Project**