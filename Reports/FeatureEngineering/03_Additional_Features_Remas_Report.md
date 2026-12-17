# TASK 3: Additional Feature Engineering Report

## 1. Introduction

This task extracts additional numerical features from support ticket
text data.

The generated features will later be integrated with TF-IDF features
for Queue Classification and Priority Classification.

No model training or feature selection is performed in this task.

## 2. Input Datasets

| Dataset | Rows |
|---|---:|
| Training | 15497 |
| Final Testing | 3873 |

Training file:
`train_Hadeel_english_corrected.csv.gz`

Testing file:
`test_Hadeel_model_ready.csv`

## 3. Text Source

The text source used for word_count and char_count is:

`processed_text`

If processed_text is available in both datasets, it is used.

Otherwise, subject and body are combined to create the text source.

The same text source is used for training and testing.

## 4. Extracted Features

| Feature | Description |
|---|---|
| word_count | Number of words in the selected text source |
| char_count | Number of characters in the selected text source |
| subject_length | Number of characters in subject after trimming whitespace |
| body_length | Number of characters in body after trimming whitespace |
| has_subject | 1 if subject contains text, otherwise 0 |

## 5. Feature Extraction Method

- Missing text values are treated as empty strings.
- word_count is calculated using split().
- char_count is calculated using the length of the selected text.
- subject_length counts the trimmed subject characters.
- body_length counts the trimmed body characters.
- has_subject indicates whether a subject is present.

The original datasets are not modified.

## 6. Training Feature Statistics

| index | word_count | char_count | subject_length | body_length | has_subject |
| --- | --- | --- | --- | --- | --- |
| count | 15497.0 | 15497.0 | 15497.0 | 15497.0 | 15497.0 |
| mean | 39.09 | 305.87 | 36.87 | 367.45 | 0.86 |
| std | 16.79 | 131.4 | 20.61 | 178.72 | 0.34 |
| min | 3.0 | 23.0 | 0.0 | 15.0 | 0.0 |
| 25% | 25.0 | 197.0 | 27.0 | 216.0 | 1.0 |
| 50% | 40.0 | 310.0 | 38.0 | 372.0 | 1.0 |
| 75% | 54.0 | 420.0 | 49.0 | 530.0 | 1.0 |
| max | 115.0 | 877.0 | 234.0 | 1147.0 | 1.0 |

## 7. Testing Feature Statistics

| index | word_count | char_count | subject_length | body_length | has_subject |
| --- | --- | --- | --- | --- | --- |
| count | 3873.0 | 3873.0 | 3873.0 | 3873.0 | 3873.0 |
| mean | 39.43 | 307.53 | 37.32 | 369.67 | 0.87 |
| std | 16.7 | 131.21 | 20.75 | 178.02 | 0.34 |
| min | 3.0 | 22.0 | 0.0 | 17.0 | 0.0 |
| 25% | 26.0 | 197.0 | 27.0 | 217.0 | 1.0 |
| 50% | 40.0 | 309.0 | 39.0 | 370.0 | 1.0 |
| 75% | 54.0 | 423.0 | 50.0 | 536.0 | 1.0 |
| max | 104.0 | 861.0 | 202.0 | 1049.0 | 1.0 |

## 8. Missing Values Check

### Training

| Feature | Missing Values |
| --- | --- |
| word_count | 0 |
| char_count | 0 |
| subject_length | 0 |
| body_length | 0 |
| has_subject | 0 |

### Testing

| Feature | Missing Values |
| --- | --- |
| word_count | 0 |
| char_count | 0 |
| subject_length | 0 |
| body_length | 0 |
| has_subject | 0 |

## 9. Validation Results

| Validation | Result Details | Status |
| --- | --- | --- |
| Training row count | 15497 | PASS |
| Testing row count | 3873 | PASS |
| Training expected row count | 15497 | PASS |
| Testing expected row count | 3873 | PASS |
| Training missing feature values | 0 | PASS |
| Testing missing feature values | 0 | PASS |
| Negative feature values | 0 | PASS |
| has_subject contains only 0 and 1 | Checked | PASS |
| Original row order preserved | Checked | PASS |
| Original ticket IDs preserved | source_row_id | PASS |
| Original group_id preserved | Checked | PASS |

## 10. Preserved Identification Columns

The following non-feature columns were preserved when available:

source_row_id, group_id

These columns are retained for matching generated features with their
original tickets and supporting later Group-aware validation.

They must not be treated as numerical model input features.

## 11. Data Leakage Considerations

- Queue and priority labels are not used to generate these features.
- No information from target labels is included in the generated features.
- No TF-IDF fitting or feature selection is performed in this task.
- No resampling is performed.
- The original training and final testing files remain unchanged.

## 12. Output Files

- `Features/Remas/extra_features_train.csv`
- `Features/Remas/extra_features_test.csv`

- `Reports/FeatureEngineering/03_Additional_Features_Remas_Report.md`

## 13. Limitations

- These features describe text length and subject availability.
- They do not capture the semantic meaning of ticket content.
- Their usefulness must be evaluated during Group-aware Cross Validation.
- Further comparison is required before deciding whether to integrate
  them with TF-IDF features.

## 14. Conclusion

Five additional numerical features were extracted from the training
and final testing datasets.

The generated files preserve the original row order and available
ticket/group identifiers, and are prepared for later feature integration.

**Status:** Feature extraction and validation completed successfully.
