
# Duplicates & Missing Values Processing Report

## Project Information

Project: SmartTicket-NLP

Stage: Duplicates & Missing Values Preprocessing

Input Dataset:
`Data/Processed/sara/english_candidates.csv`
Output Dataset:
`Data/Processed/duplicates_missing/duplicates_missing_processed.csv`
---
## 1. Dataset Overview

- Initial Records: 19,371
- Initial Features: 23
- Final Records: 19,371
- Final Features: 23
---

## 2. Exact Duplicate Analysis

- Exact Duplicate Rows Detected: 0
- Exact Duplicate Rows Removed: 0
- Rows After Duplicate Removal: 19,371
Fully identical records were removed to reduce
unnecessary data redundancy.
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

The following processing rules were applied:

1. Whitespace-only values were converted into missing values.

2. Records were removed only when both subject
   and body were missing.

3. Missing subject values were replaced with
   empty strings.

4. Missing body values were replaced with
   empty strings.

5. Missing target labels were preserved without
   assigning artificial values.

6. Other missing values were retained.

Records Removed Due to Missing Text:
0
---

## 5. Text Duplicate Analysis

Repeated Text Records:
0

Repeated Text Groups:
0

Text duplicates were detected using normalized
subject and body values.

Normalization included:

- Removing leading and trailing whitespace.
- Case-insensitive comparison.
- Collapsing repeated whitespace.

Original text values were preserved.

Text duplicates were retained because they may
represent legitimate independent support tickets.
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

Missing labels were not automatically filled.

Before supervised model training, records
without the required target label must be handled
according to the selected classification task.
---

## 8. Processing Decisions

- Removed fully identical rows.
- Removed records without usable subject or body.
- Preserved original text content.
- Preserved non-text metadata.
- Retained repeated ticket texts.
- Retained conflicting labels for review.
- Avoided generating artificial target labels.
---

## 9. Recommendations for Next Stages

1. Review conflicting labels before model training.

2. Handle missing target labels separately for
   ticket routing and priority classification.

3. Prevent data leakage by ensuring identical
   ticket texts do not appear in both training
   and testing datasets.

4. Avoid using the answer field as an input feature
   if it contains information generated after
   ticket routing.

5. Continue with the next preprocessing stage
   using the generated processed dataset.

6. When reloading the CSV, note that pandas may
   interpret empty strings as NaN by default.
---

## 10. Final Validation

- Row Count Validation: PASSED
- Missing Text Validation: PASSED
- Exact Duplicate Validation: PASSED

Final Dataset Records: 19,371

Processing Status: COMPLETED
