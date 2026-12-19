# Smart Ticket Routing and Priority Classification Using NLP

## 1. Project Overview

SmartTicket-NLP is a Natural Language Processing (NLP) project that aims to automatically classify customer support tickets into two prediction targets:

- **Queue:** Identifies the department responsible for handling the ticket.
- **Priority:** Identifies the urgency level of the ticket (Low, Medium, or High).

The main objective is to support automated ticket routing, reduce manual classification effort, and help support teams handle incoming requests more efficiently.

The project uses a multilingual customer support ticket dataset and focuses on English-language records prepared through a structured preprocessing pipeline.

## 2. Dataset Description

The original dataset contains **28,587 records** and 23 initial features.

After language filtering and preprocessing, the data was prepared for feature engineering and model development.

The final modeling dataset contains **19,370 records**, divided into:

| Dataset | Number of Records |
|---|---:|
| Training Set | 15,497 |
| Test Set | 3,873 |
| **Total** | **19,370** |

The train/test split follows a group-aware strategy to prevent records belonging to the same source group from appearing in both sets.

### Prediction Targets

- `queue`: Support department classification.
- `priority`: Ticket priority classification.

The primary text input is the cleaned ticket text represented using TF-IDF features.

## 3. Project Workflow

The project follows these main stages:

### Stage 1: Language Filtering and Data Inspection

- Detecting the language of ticket records using Lingua.
- Identifying English-language candidates.
- Reviewing uncertain language detections.
- Preparing the English records for subsequent processing.

### Stage 2: Duplicate and Missing Value Handling

- Identifying duplicate records.
- Inspecting missing values.
- Applying the required data cleaning procedures.
- Preparing the dataset for text processing.

### Stage 3: Text Cleaning

- Cleaning ticket text.
- Handling text formatting and unwanted content.
- Preserving the required dataset structure.
- Preparing the text for subsequent NLP operations.

### Stage 4: Tokenization and Lemmatization

- Tokenizing the cleaned text.
- Applying lemmatization.
- Handling stopwords as part of text preparation.
- Preparing the processed text for feature extraction.

### Stage 5: Exploratory Data Analysis (EDA)

EDA is performed separately from the main machine learning pipelines.

The analysis includes:

- Department distribution.
- Priority distribution.
- Department versus priority distribution.
- Most frequent words.
- Vocabulary analysis.
- Text length analysis.

The generated figures are stored in:

`EDA/Figures_Raneem/`

### Stage 6: Feature Engineering

Feature engineering is organized into five tasks:

**Task 1: TF-IDF Vectorization**
- Applying TF-IDF vectorization.
- Generating unigram and unigram-bigram representations.
- Fitting vectorizers on training data and transforming test data using the fitted vectorizers.

**Task 2: N-gram Feature Selection**
- Comparing unigram and bigram configurations.
- Evaluating Chi-square feature selection with different feature limits.
- Using group-aware cross-validation for configuration comparison.

**Task 3: Additional Numerical Features**

Five numerical features are extracted:

- `word_count`
- `char_count`
- `subject_length`
- `body_length`
- `has_subject`

**Task 4: Feature Integration**
- Combining text and numerical features.
- Applying scaling to numerical features.
- Preserving sparse matrix representations where appropriate.
- Ensuring that transformations are fitted on training data only.

**Task 5: Feature Evaluation**
- Comparing different feature configurations.
- Evaluating the impact of numerical features.
- Evaluating feature selection strategies.
- Selecting the best feature configuration for each prediction target.

The selected configurations are:

- **Queue:** Unigrams and bigrams without additional numerical features.
- **Priority:** Unigrams and bigrams combined with numerical features.

### Stage 7: Model Training and Comparison

Four machine learning algorithms are evaluated:

1. Logistic Regression
2. Linear Support Vector Machine (Linear SVM)
3. Multinomial Naive Bayes
4. Random Forest

The models are compared using shared group-aware cross-validation splits to support a fair comparison.

### Stage 8: Model Evaluation

The selected models are evaluated using the held-out test dataset.

Evaluation includes:

- Accuracy
- Macro F1-score
- Precision
- Recall
- Classification reports
- Confusion matrices

Cross-validation results are used for model selection, while the held-out test set is reserved for final performance evaluation.

## 4. Feature Engineering Results

Feature configurations were compared using three-fold Stratified Group K-Fold cross-validation.

The final feature evaluation identified different best configurations for the two prediction targets:

| Prediction Target | Selected Feature Configuration |
|---|---|
| Queue | Unigrams + Bigrams |
| Priority | Unigrams + Bigrams + Numerical Features |

The experiments indicated that adding numerical features improved Priority Macro F1 slightly, while the text-only configuration performed better for Queue.

Chi-square feature selection did not outperform the full unigram-bigram configuration in the evaluated experiments.

## 5. Model Comparison Results

The following table summarizes the mean Macro F1-scores obtained during cross-validation.

| Model | Queue Macro F1 | Priority Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.333796 | **0.424202** |
| Linear SVM | **0.335497** | 0.420362 |
| Multinomial Naive Bayes | 0.307357 | 0.421549 |
| Random Forest | 0.322917 | 0.417083 |

### Selected Models

Based on cross-validation Macro F1:

- **Queue Classification:** Linear SVM.
- **Priority Classification:** Logistic Regression.

The final model selection is based on cross-validation results rather than held-out test performance, avoiding model selection based on the test set.

## 6. Final Test Evaluation

The selected models were evaluated on the held-out test dataset containing 3,873 records.

| Model | Target | Accuracy | Macro F1 |
|---|---|---:|---:|
| Linear SVM | Queue | 0.393752 | **0.353764** |
| Logistic Regression | Priority | 0.451846 | **0.433717** |

These results represent the final test performance of the models selected through cross-validation.

Random Forest achieved higher accuracy on the test set for both targets, but it was not selected because model selection was based on cross-validation Macro F1.

## 7. Evaluation Metrics

The project uses the following metrics to evaluate classification performance:

- **Accuracy:** Measures the proportion of correctly classified records.
- **Precision:** Measures how many records predicted as a particular class actually belong to that class.
- **Recall:** Measures how many actual records of a class were correctly identified.
- **Macro F1-score:** Calculates the F1-score independently for each class and gives all classes equal weight.
- **Confusion Matrix:** Shows the distribution of correct and incorrect predictions across classes.

Macro F1 is particularly useful for evaluating classification performance when class distributions are imbalanced because it gives equal importance to each class.

## 8. Repository Structure

The repository is organized into the following directories and files:

```text
SmartTicket-NLP/
│
├── Data/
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
│   ├── Model_One/
│   ├── Model_Two/
│   ├── Model_Three/
│   ├── Random_Forest/
│   └── Model_Comparison/
│
├── Evaluation/
│
├── Reports/
│   ├── ClassImbalance/
│   ├── FeatureEngineering/
│   ├── Model_Pipeline/
│   └── Preprocessing/
│
├── Rerun_Results/
│
├── run_preprocessing_pipeline.py
├── run_feature_engineering_pipeline.py
├── run_models_pipeline.py
├── requirements.txt
└── README.md
```

### Directory Description

- **Data/**: Contains the original and processed datasets used throughout the project.
- **Preprocessing/**: Contains scripts for language filtering, duplicate and missing value handling, text cleaning, dataset preparation, and validation.
- **EDA/**: Contains the exploratory data analysis script and generated figures.
- **Feature Engineering/**: Contains the scripts responsible for TF-IDF vectorization, n-gram feature selection, numerical feature extraction, feature integration, imbalance validation, and feature evaluation. The shared `feature_transformers.py` module provides reusable transformations.
- **Features/**: Stores generated feature matrices, vectorizers, configurations, and validation results for the different feature engineering tasks.
- **Models/**: Contains the trained models, shared cross-validation splits, model-specific results, and model comparison outputs.
- **Evaluation/**: Contains final evaluation reports, classification results, and confusion matrices.
- **Reports/**: Stores reports documenting the preprocessing, feature engineering, class imbalance, and model pipeline stages.
- **Rerun_Results/**: Stores outputs generated during pipeline reruns, including processed datasets, feature artifacts, and reports.

The three pipeline scripts in the project root allow the preprocessing, feature engineering, and model training workflows to be executed independently.

## 9. Technologies and Libraries

The project uses the following technologies and libraries:

### Programming Language
- Python 3.13.x

### Data Processing
- NumPy
- Pandas
- SciPy

### Natural Language Processing
- spaCy
- NLTK
- Lingua Language Detector

### Machine Learning
- Scikit-learn

### Feature Engineering
- TF-IDF Vectorization
- N-gram Feature Extraction
- Chi-square Feature Selection
- Numerical Feature Extraction
- Feature Integration

### Visualization
- Matplotlib
- Seaborn

### Utilities
- Joblib
- Threadpoolctl
- Tabulate

## 10. Installation and Setup

### 10.1. Clone the Repository

```bash
git clone <repository-url>
cd SmartTicket-NLP
```

### 10.2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 10.3. Activate the Environment

On Linux / WSL:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 10.4. Install Dependencies

Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

The project uses a unified reproducible runtime tested with:

- CPython 3.13.x
- scikit-learn 1.9.1

The English spaCy model (`en_core_web_sm`) is included as a direct wheel dependency in `requirements.txt` and is installed with the other dependencies.

## 11. Running the Project

Run the main pipelines from the project root directory.

### Preprocessing Pipeline

```bash
python run_preprocessing_pipeline.py
```

### Feature Engineering Pipeline

```bash
python run_feature_engineering_pipeline.py
```

### Model Training and Comparison Pipeline

```bash
python run_models_pipeline.py
```

### Exploratory Data Analysis

EDA is independent of the main machine learning pipelines and can be executed separately:

```bash
python EDA/EDA_Raneem.py
```

## 12. Project Outputs

The repository contains the following outputs:

- Processed training and test datasets.
- TF-IDF vectorizers.
- Sparse text feature matrices.
- Extracted numerical features.
- Integrated feature matrices.
- Saved trained machine learning models.
- Cross-validation results.
- Model comparison reports.
- Feature evaluation reports.
- Classification reports.
- Confusion matrices.
- EDA figures.
- Preprocessing and validation reports.

The `Reports/` directory contains documentation and reports for the different project stages.

The `Evaluation/` directory contains the final evaluation outputs, including classification reports and confusion matrices.

## 13. Reproducibility

To maintain consistency across experiments:

- The project uses pinned library versions in `requirements.txt`.
- TF-IDF vectorizers are fitted using training data only.
- Numerical scaling is fitted using training data only.
- Test data is transformed using the fitted training transformations.
- Group-aware splitting is used to prevent group overlap between training and test sets.
- Shared cross-validation splits are used for model comparison.
- The held-out test set is reserved for final evaluation.

The tested environment uses CPython 3.13.x and scikit-learn 1.9.1.

## 14. Project Status

**Status: Model Training and Evaluation Completed.**

The project includes:

- Dataset inspection and preprocessing.
- Language filtering and text cleaning.
- Exploratory data analysis.
- Tokenization and lemmatization.
- TF-IDF vectorization and feature engineering.
- Feature integration and evaluation.
- Training and comparison of four machine learning algorithms.
- Cross-validation-based model selection.
- Final held-out test evaluation.

The selected models are:

- **Linear SVM** for Queue Classification.
- **Logistic Regression** for Priority Classification.

The project demonstrates an end-to-end NLP workflow for automated customer support ticket routing and priority classification.
