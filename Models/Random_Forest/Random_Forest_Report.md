# SmartTicket-NLP -- Random Forest Classification

## 1. Project Objective

This stage implements and evaluates Random Forest classifiers for
automated support ticket classification within the SmartTicket-NLP
project.

Two independent classification models were developed:

-   **Queue Classification:** Predicts the appropriate department
    responsible for handling a support ticket.
-   **Priority Classification:** Predicts the priority level of a
    support ticket.

The objective is to evaluate Random Forest under the shared experimental
conditions established by the team and provide reproducible results for
the final model comparison.

## 2. Dataset

The training dataset contains 15,497 processed support tickets.

The following existing project files were used:

-   `Data/Processed/train_Hadeel_english_corrected.csv.gz`
-   `Features/Remas/extra_features_train.csv`
-   `Models/Shared/train_row_ids.csv`
-   `Models/Shared/queue_cv_splits.npz`
-   `Models/Shared/priority_cv_splits.npz`

The held-out test dataset contains 3,873 tickets (final modeling total:
19,370 tickets). It was excluded from classifier training,
transformation fitting, hyperparameter tuning, and model selection,
while participating in documented preprocessing and descriptive
validation activities prior to final held-out evaluation.

## 3. Data Validation

Before training, several validation checks were performed:

-   Training dataset size verification.
-   Required column verification.
-   Unique source row identifiers.
-   Missing value verification.
-   Non-empty processed text verification.
-   Numerical feature validity.
-   Row alignment between the training dataset, numerical features, and
    shared cross-validation identifiers.
-   Training and validation group separation.
-   Complete validation coverage across the three folds.

All implemented validation checks passed successfully.

## 4. Feature Configuration

The feature configurations follow the selected configurations from the
previous feature engineering stage.

  Target     Text Features               Numerical Features
  ---------- --------------------------- --------------------
  Queue      Unigrams + Bigrams TF-IDF   No
  Priority   Unigrams + Bigrams TF-IDF   Yes

### 4.1 Text Features

The `processed_text` column was used as the textual input.

The existing TF-IDF configuration was preserved:

  Parameter       Value
  --------------- ---------
  ngram_range     (1, 2)
  lowercase       False
  token_pattern   `\S+`
  stop_words      None
  min_df          2
  max_df          0.95
  max_features    None
  sublinear_tf    True
  norm            l2
  use_idf         True
  smooth_idf      True
  dtype           float32

### 4.2 Numerical Features

The Priority classifier additionally uses five numerical features:

-   `word_count`
-   `char_count`
-   `subject_length`
-   `body_length`
-   `has_subject`

`StandardScaler` was fitted locally within each training fold to
maintain consistency with the existing feature engineering configuration
(whereas Multinomial Naive Bayes uses clipped `MinMaxScaler` to keep
Priority inputs non-negative).

## 5. Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple
decision trees to produce classification predictions.

Separate Random Forest classifiers were trained for Queue and Priority.

The following parameters were fixed across all experiments:

  Parameter      Value
  -------------- ----------
  class_weight   balanced
  max_features   sqrt
  random_state   42
  n_jobs         2

Balanced class weights were used to address class imbalance by assigning
greater importance to underrepresented classes.

## 6. Hyperparameter Experiments

Three hyperparameter configurations were evaluated.

  ----------------------------------------------------------------------
  Configuration       Number of Trees Maximum Depth  Minimum Samples per
                                                                    Leaf
  --------------- ------------------- -------------- -------------------
  Config 1                         60 None                             1

  Config 2                        100 None                             1

  Config 3                        100 40                               2
  ----------------------------------------------------------------------

These configurations were selected to investigate model performance and
complexity while maintaining reasonable computational requirements.

The search was limited to these three configurations and does not
represent exhaustive hyperparameter optimization.

## 7. Cross-Validation Methodology

Separate target-specific three-fold Stratified Group Cross-Validation
splits (`Models/Shared/queue_cv_splits.npz` and
`Models/Shared/priority_cv_splits.npz`) were generated once per target
and reused across all four model families within each target.

Each configuration was evaluated across three folds for each target.

Total cross-validation experiments:

**2 targets × 3 configurations × 3 folds = 18 experiments.**

The following evaluation metrics were recorded:

-   Accuracy
-   Macro Precision
-   Macro Recall
-   Macro F1-score
-   Training time
-   Number of generated features

Mean Macro F1-score was used as the primary model selection criterion.
Standard deviation was used to assess fold-level performance stability
and as a secondary selection criterion in case of equal mean Macro
F1-scores.

## 8. Data Leakage Prevention

To prevent data leakage, feature transformations were fitted
independently within each cross-validation fold.

For every fold:

1.  The shared training and validation indices were loaded.
2.  TF-IDF was fitted using only the training partition.
3.  StandardScaler was fitted using only the training partition when
    numerical features were required.
4.  The validation partition was transformed using the fitted feature
    transformers.
5.  Random Forest was trained using the transformed training partition.
6.  Predictions and evaluation metrics were calculated using the
    validation partition.

Precomputed full-training TF-IDF matrices and previously fitted
full-training scalers were not used during cross-validation.

Group separation was verified to prevent related tickets from appearing
in both training and validation partitions.

The held-out test dataset was excluded from classifier training,
transformation fitting, hyperparameter tuning, and CV model selection
(having been involved only in documented preprocessing and descriptive
validation prior to final held-out evaluation).

## 9. Experimental Results

### 9.1 Queue Classification

  -------------------------------------------------------------------------
  Config      Accuracy       Macro Macro             Macro F1        F1 Std
                         Precision Recall
  -------- ----------- ----------- ----------- -------------- -------------
  1           0.389817    0.399228 0.307093          0.319050      0.005802

  2           0.401110    0.416575 0.310197      **0.322917**      0.000518

  3           0.336000    0.287672 0.323307          0.289897      0.000997
  -------------------------------------------------------------------------

Config 2 achieved the highest mean Macro F1-score and the lowest Macro
F1 standard deviation among the evaluated Queue configurations.

### 9.2 Priority Classification

  -------------------------------------------------------------------------
  Config      Accuracy       Macro Macro             Macro F1        F1 Std
                         Precision Recall
  -------- ----------- ----------- ----------- -------------- -------------
  1           0.464283    0.433484 0.419416      **0.417083**      0.005992

  2           0.466607    0.434362 0.419189          0.415576      0.008757

  3           0.438408    0.414967 0.416028          0.415189      0.007438
  -------------------------------------------------------------------------

Config 1 achieved the highest mean Macro F1-score and the lowest Macro
F1 standard deviation among the evaluated Priority configurations.

Although Config 2 achieved slightly higher accuracy, Config 1 was
selected because Macro F1 was the primary evaluation metric.

## 10. Best Configuration Fold-Level Results

  Target       Best Config   Fold 1 F1   Fold 2 F1   Fold 3 F1    Mean F1
  ---------- ------------- ----------- ----------- ----------- ----------
  Queue                  2    0.323449    0.323087    0.322216   0.322917
  Priority               1    0.421876    0.408635    0.420738   0.417083

The selected Queue configuration demonstrated consistent performance
across the three validation folds.

The selected Priority configuration showed greater variation across
folds but achieved the highest mean Macro F1-score among its evaluated
configurations.

## 11. Training Time

The average training times, including feature fitting and classifier
training, were recorded as follows:

  Configuration     Queue (seconds)   Priority (seconds)
  --------------- ----------------- --------------------
  Config 1                 5.328512             5.539775
  Config 2                 8.058605             9.115920
  Config 3                 1.624169             1.961913

Training times depend on the hardware and execution environment.

## 12. Selected Hyperparameters

  Parameter            Queue      Priority
  -------------------- ---------- ----------
  Best Configuration   2          1
  n_estimators         100        60
  max_depth            None       None
  min_samples_leaf     1          1
  class_weight         balanced   balanced
  max_features         sqrt       sqrt
  random_state         42         42
  Mean Macro F1        0.322917   0.417083
  Macro F1 Std         0.000518   0.005992

## 13. Final Model Training and Serialization

After selecting the best hyperparameters, each Random Forest pipeline
was retrained using the complete training dataset.

The saved pipelines include both feature transformations and the trained
Random Forest classifier.

The following models were generated:

-   `best_queue_model.joblib`
-   `best_priority_model.joblib`

Both models were successfully reloaded, and prediction consistency was
verified using ten training samples.

This verification confirms serialization consistency and is not a
measure of generalization performance.

## 14. Generated Deliverables

  ---------------------------------------------------------------------
  File                               Description
  ---------------------------------- ----------------------------------
  train_random_forest.py             Reproducible training and
                                     evaluation script

  cv_fold_results.csv                Detailed results of all 18
                                     cross-validation experiments

  cv_summary.csv                     Aggregated cross-validation
                                     metrics

  best_hyperparameters.json          Selected hyperparameters for both
                                     targets

  best_queue_model.joblib            Trained Queue classification
                                     pipeline

  best_priority_model.joblib         Trained Priority classification
                                     pipeline

  Random_Forest_Report.md            Methodology, experimental results,
                                     and documentation
  ---------------------------------------------------------------------

## 15. Reproducibility

The implementation uses Python, NumPy, pandas, scikit-learn, and joblib.

Select **Python 3.13** (`3.13.18` validated runtime) before creating a
virtual environment, then install the authoritative root dependencies
from the repository root:

`python -m pip install -r requirements.txt`

Run the training script:

`python Models/Random_Forest/train_random_forest.py`

The original training data, numerical features, and shared
cross-validation files must be available in their existing project
locations.

A fixed random state of 42 was used to support reproducibility.

## 16. Limitations

-   Only three Random Forest hyperparameter configurations were
    evaluated.
-   The reported classification performance remains modest.
-   Balanced class weights address class imbalance but do not guarantee
    equally strong performance across all classes.
-   The evaluation covers one held-out test split; performance may vary
    on other ticket distributions or future data.
-   The results must be compared with the other classifiers before
    determining the best overall model.

## 17. Conclusion

The Random Forest modeling stage was completed for both Queue and
Priority classification.

The best Queue configuration achieved a mean cross-validation Macro
F1-score of **0.322917**, while the best Priority configuration achieved
**0.417083**.

On the held-out test set, the Queue model achieved **0.418280 Accuracy**
and **0.351212 Macro F1**. The Priority model achieved **0.475084
Accuracy** and **0.431500 Macro F1**.

The implementation reused the shared group-aware cross-validation splits
and applied fold-specific feature fitting to prevent data leakage. Both
final pipelines were trained, saved, and successfully reloaded.

These results are ready to be compared with the other classifiers.
Cross-validation Macro F1 was used for model selection, while the
held-out test results provide the final independent evaluation.

## 18. Verified Local Environment

The saved Random Forest pipelines were successfully loaded and tested in
the following local environment:

  Dependency     Version
  -------------- ---------
  Python         3.13.18
  scikit-learn   1.9.1
  joblib         1.6.0
  NumPy          2.5.3
  pandas         3.0.5
  SciPy          1.18.1

Both saved models passed loading and prediction smoke tests.

The Python version shown above reflects the environment used for the
latest pipeline run. The remaining dependency versions should be
confirmed against the active environment before treating this table as a
fully verified environment specification.

Compatibility with other environments has not yet been verified. The
held-out test set was evaluated separately and was not used during model
fitting or hyperparameter selection.
