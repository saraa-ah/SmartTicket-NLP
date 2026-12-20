
# Duplicates & Missing Values Preprocessing Report

## Project Information

**Project:** SmartTicket-NLP

**Stage:** Stage 2 - Duplicates & Missing Values

**Input Dataset:**
`Rerun_Results/Data/Processed/english_candidates_Sara.csv`

**Output Dataset:**
`Rerun_Results/Data/Processed/duplicates_missing_processed_Remas.csv`
---

## 1. Dataset Overview

| Metric | Value |
|---|---:|
| Initial Records (Stage 1 English candidates) | 19,371 |
| Stage 1 Input Columns (16 original raw + 7 language-filtering) | 23 |
| Final Records | 19,371 |
| Final Columns | 23 |
---

## 2. Exact Duplicate Analysis

| Metric | Count |
|---|---:|
| Exact Duplicates Detected | 0 |
| Exact Duplicates Removed | 0 |
| Rows After Duplicate Removal | 19,371 |

Exact duplicates were identified by comparing
all original dataset columns while excluding
language-filtering metadata.

The `source_row_id` column was excluded from
duplicate comparison but preserved in the
processed dataset.

The first occurrence of each duplicate record
was retained.
---

## 3. Missing Values Analysis

| Column | Missing Before | Missing Percentage | Missing After |
|---|---:|---:|---:|
| subject | 2,634 | 13.60% | 0 |
| body | 0 | 0.00% | 0 |
| answer | 6 | 0.03% | 6 |
| type | 0 | 0.00% | 0 |
| queue | 0 | 0.00% | 0 |
| priority | 0 | 0.00% | 0 |
| language | 0 | 0.00% | 0 |
| version | 0 | 0.00% | 0 |
| tag_1 | 0 | 0.00% | 0 |
| tag_2 | 6 | 0.03% | 6 |
| tag_3 | 73 | 0.38% | 73 |
| tag_4 | 1,950 | 10.07% | 1,950 |
| tag_5 | 9,293 | 47.97% | 9,293 |
| tag_6 | 15,388 | 79.44% | 15,388 |
| tag_7 | 18,082 | 93.35% | 18,082 |
| tag_8 | 19,049 | 98.34% | 19,049 |
| source_row_id | 0 | 0.00% | 0 |
| predicted_language | 0 | 0.00% | 0 |
| detection_confidence | 0 | 0.00% | 0 |
| english_confidence | 0 | 0.00% | 0 |
| language_filter_category | 0 | 0.00% | 0 |
| filter_reason | 0 | 0.00% | 0 |
| detection_evidence | 0 | 0.00% | 0 |
---

## 4. Missing Values Handling

The following rules were applied:
1. Whitespace-only values were converted into missing values.
2. Records were removed only when both subject and body were missing.
3. Missing subject values were replaced with empty strings.
4. Missing body values were replaced with empty strings.
5. Missing target labels were retained without imputation.
6. Other missing values were preserved.

**Records Removed Due to Missing Text:** 0
---

## 5. Text Duplicate Analysis

| Metric | Count |
|---|---:|
| Repeated Text Records | 0 |
| Repeated Text Groups | 0 |

Text duplicates were identified using normalized
subject and body values.

Normalization included:
- Removing leading and trailing whitespace.
- Case-insensitive comparison.
- Collapsing repeated whitespace.

Text normalization was used only for comparison.

The original text content was preserved.

Remaining text duplicates were retained because
they may represent independent support tickets.
---

## 6. Conflicting Labels Analysis

- `queue`: 0 conflicting text groups
- `priority`: 0 conflicting text groups

Conflicting labels occur when identical ticket
texts have different classification labels.

These records were retained for further review.
---

## 7. Missing Target Labels

- `queue`: 0 missing labels (retained, not imputed)
- `priority`: 0 missing labels (retained, not imputed)

Missing target labels were not automatically
filled with artificial values.

Records with missing labels should be handled
according to the selected classification task
before supervised model training.
---

## 8. Processing Decisions

- Removed exact duplicate records when detected.
- Excluded language-filtering metadata from duplicate comparison.
- Preserved source row identifiers.
- Removed records with both text fields missing.
- Filled missing subject and body values with empty strings.
- Preserved original non-text metadata.
- Retained remaining repeated ticket texts.
- Retained conflicting labels for review.
- Avoided generating artificial target labels.
---

## 9. Processing Validation

| Validation Check | Result |
|---|---|
| Row Count | PASS |
| Column Preservation | PASS |
| Source ID Uniqueness | PASS |
| Source ID Completeness | PASS |
| No Exact Duplicates | PASS |
| No Empty Text Records | PASS |
| No Missing Text Values | PASS |
| Original Row Order | PASS |
| Original IDs Preserved | PASS |
| Expected Data Preservation | PASS |
| Missing Labels Preserved | PASS |
**Processing Validation Status: PASSED**
---

## 10. Saved File Validation

| Validation Check | Result |
|---|---|
| File Exists | PASS |
| Saved Row Count | PASS |
| Saved Column Count | PASS |
| Saved Column Names | PASS |
| Saved Source IDs | PASS |
| Saved Source IDs Unique | PASS |
| Saved Text Not Completely Missing | PASS |

**Saved File Validation Status: PASSED**
---

## 11. Recommendations for Next Stages

1. Review conflicting labels before model training.

2. Handle missing target labels according to
   the selected classification task.

3. Prevent data leakage by ensuring identical
   ticket texts do not appear in both training
   and testing datasets.

4. Avoid using the answer field as an input
   feature if it contains information generated
   after ticket routing.

5. Continue preprocessing using the generated
   processed dataset.

6. When reloading the CSV, remember that pandas
   may interpret empty strings as NaN by default.
---

## 12. Final Summary

| Metric | Value |
|---|---:|
| Initial Records | 19,371 |
| Exact Duplicates Removed | 0 |
| Missing Text Records Removed | 0 |
| Final Records | 19,371 |
| Remaining Repeated Text Records | 0 |

**Processing Status: COMPLETED**

**Validation Status: PASSED**
