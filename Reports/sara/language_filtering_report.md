# Language Filtering and Data Inspection — Handoff Report

## 1. Purpose and next step

This stage inspects the original support-ticket dataset, detects the language of the customer-written body, and selects high-confidence English records for the next preprocessing stage. The raw file is not edited. The existing language label, agent answer, and classification labels are not used as language-detection evidence.

**Next input:** `Data/Processed/sara/english_candidates.csv`. Review `Data/Processed/sara/manual_review.csv` separately before deciding whether to include any of its rows. Do not automatically append manual-review records.

## 2. Source data and integrity

- Source file: `Data/rowdata.csv`
- Source records: 28,587
- Source columns: 16
- File size: 25,967,766 bytes
- SHA-256: `bc5061217353110d36be423f25cdc515d16996b54aa845243553c6ff330893c2`
- Original file unchanged: YES
- Original columns: `subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, `tag_1`, `tag_2`, `tag_3`, `tag_4`, `tag_5`, `tag_6`, `tag_7`, `tag_8`

## 3. Prediction targets and class distributions

The project will later predict `queue` (department) and `priority` (urgency). Both target columns remain unchanged. The candidate text inputs are `subject` and `body`. This script only filters languages; it does not train a prediction model. Never use `queue`, `priority`, or the agent-written `answer` as complaint text features.

### Queue distribution

| Queue | Raw | English | Manual review |
| --- | --- | --- | --- |
| Technical Support | 8362 | 5691 | 118 |
| Product Support | 5252 | 3571 | 88 |
| Customer Service | 4268 | 2834 | 64 |
| IT Support | 3433 | 2318 | 74 |
| Billing and Payments | 2788 | 1889 | 36 |
| Returns and Exchanges | 1437 | 994 | 20 |
| Service Outages and Maintenance | 1148 | 782 | 20 |
| Sales and Pre-Sales | 918 | 575 | 27 |
| Human Resources | 576 | 398 | 5 |
| General Inquiry | 405 | 267 | 8 |

### Priority distribution

| Priority | Raw | English | Manual review |
| --- | --- | --- | --- |
| medium | 11515 | 7824 | 194 |
| high | 11178 | 7508 | 183 |
| low | 5894 | 3987 | 83 |

- English records missing queue: 0
- English records missing priority: 0

## 4. Missing values by column

| Column | Missing | Percentage |
| --- | --- | --- |
| subject | 3838 | 13.43% |
| body | 0 | 0.00% |
| answer | 7 | 0.02% |
| type | 0 | 0.00% |
| queue | 0 | 0.00% |
| priority | 0 | 0.00% |
| language | 0 | 0.00% |
| version | 0 | 0.00% |
| tag_1 | 0 | 0.00% |
| tag_2 | 13 | 0.05% |
| tag_3 | 136 | 0.48% |
| tag_4 | 3058 | 10.70% |
| tag_5 | 14042 | 49.12% |
| tag_6 | 22713 | 79.45% |
| tag_7 | 26547 | 92.86% |
| tag_8 | 28022 | 98.02% |

Missing values are reported only; this stage does not fill or remove them.

## 5. Duplicate inspection

- Duplicate complete rows beyond the first occurrence: 0
- Duplicate non-null body values beyond the first occurrence: 0
- Unique subject/body combinations: 28,587
- Duplicates are not removed in this stage.

## 6. Language detection rules

- Detector: Lingua, all supported spoken languages.
- Primary evidence: `body`; `subject` is checked independently for disagreements.
- Minimum body length: 25 characters and 4 whitespace-separated words.
- Minimum detector relative confidence: 0.70.
- Minimum difference between the first and second language scores: 0.25.
- Subject/body disagreement is flagged when the subject has at least 3 words and both relevant confidence scores reach their thresholds.
- Substantial sentence-level language mixing is flagged for review.
- Confidence scores are relative detector scores, not verified probabilities of correctness.
- English candidates pass the rules and have predicted language `en`; non-English candidates are excluded from the next English-only stage; uncertain records go to manual review.

## 7. Classification results

| Category | Rows | Share |
| --- | --- | --- |
| ENGLISH_CANDIDATE | 19319 | 67.58% |
| NON_ENGLISH_CANDIDATE | 8808 | 30.81% |
| MANUAL_REVIEW | 460 | 1.61% |

## 8. Detected languages

| Language code | Rows | Share |
| --- | --- | --- |
| en | 19670 | 68.81% |
| de | 8904 | 31.15% |
| es | 5 | 0.02% |
| pt | 4 | 0.01% |
| fr | 3 | 0.01% |
| pl | 1 | 0.00% |

## 9. Manual review breakdown

| Reason | Rows |
| --- | --- |
| low_confidence_or_ambiguous | 275 |
| short_customer_text | 138 |
| subject_body_disagreement | 44 |
| substantial_code_switching | 3 |

Review records with missing or short text, low confidence, subject/body disagreement, or mixed languages. Confirm the actual language by examining the customer body and subject. Only manually verified English records should be added to the next-stage input, and any such decision should be documented.

## 10. Files produced

- `Data/Processed/sara/english_candidates.csv`: 19,319 records; the next preprocessing input.
- `Data/Processed/sara/manual_review.csv`: 460 records; separate manual verification queue.
- `Reports/sara/language_filtering_report.md`: this complete report.
- Non-English records are counted in this report but are not exported separately.
- Both CSV files retain all original columns and add `source_row_id` and language-detection metadata.

## 11. Validation checks

| Test | Result |
| --- | --- |
| Every original row classified exactly once | PASS |
| All categories are valid | PASS |
| Category counts add up to original row count | PASS |
| English output contains English candidates only | PASS |
| Manual review output contains review records only | PASS |
| Confidence scores are within 0 and 1 | PASS |
| Original column values are preserved | PASS |
| Original raw file is unchanged | PASS |
| English queue and priority unchanged | PASS |
| Review queue and priority unchanged | PASS |

**Overall validation: PASS**

## 12. Handoff instructions for the next team member

1. Read `Data/Processed/sara/english_candidates.csv`, not the raw multilingual dataset.
2. Keep `source_row_id` so records can be traced back to the original dataset.
3. Inspect missing values and duplicates before choosing how to handle them; they were not fixed in this stage.
4. Perform the agreed next preprocessing operations and save the new result in a different student-specific folder under `Data/Processed/`.
5. Keep `queue` and `priority` as separate target labels for future prediction; do not use them or `answer` as input complaint text.
6. Keep `manual_review.csv` separate until its records have been manually checked.

Execution time: 305.0 seconds.
