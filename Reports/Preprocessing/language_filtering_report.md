# Language Filtering and Data Inspection — Handoff Report

## Purpose

Detect likely English customer-written ticket bodies and preserve original columns. Only English candidates proceed to the next preprocessing step. Excluded rows are counted but not exported to extra CSV files.

## Source integrity

- Source: `Data/rowdata.csv` (original external dataset title, source URL, and license are not recorded in repository metadata and remain unverified)
- Total rows: 28,587
- Original columns (16): subject, body, answer, type, queue, priority, language, version, tag_1, tag_2, tag_3, tag_4, tag_5, tag_6, tag_7, tag_8
- SHA-256: `07f2268c5672e4a4f548f4ab1fd3fa43e76fb8511c432f3857f37c0993aed485`
- Raw file unchanged: YES

## Data inspection

- Blank/whitespace-only body values: 0
- Fully duplicate rows beyond first: 0
- Duplicate body values (excluding missing) beyond first: 0
- Duplicate subject/body pairs beyond first: 0
- Median body word count: 55.0
- Body word count range: 1–186

### Missing values

| Column | Missing | Percent |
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

### Queue distribution (original vs English candidates)

| Queue | Raw | English |
| --- | --- | --- |
| Technical Support | 8362 | 5701 |
| Product Support | 5252 | 3583 |
| Customer Service | 4268 | 2841 |
| IT Support | 3433 | 2323 |
| Billing and Payments | 2788 | 1899 |
| Returns and Exchanges | 1437 | 994 |
| Service Outages and Maintenance | 1148 | 784 |
| Sales and Pre-Sales | 918 | 577 |
| Human Resources | 576 | 401 |
| General Inquiry | 405 | 268 |

### Priority distribution (original vs English candidates)

| Priority | Raw | English |
| --- | --- | --- |
| medium | 11515 | 7849 |
| high | 11178 | 7525 |
| low | 5894 | 3997 |

## Language filtering results

| Category | Rows | Percent |
| --- | --- | --- |
| ENGLISH_CANDIDATE | 19371 | 67.76% |
| EXCLUDED_NON_ENGLISH | 8883 | 31.07% |
| EXCLUDED_UNCERTAIN | 333 | 1.16% |

### Decision reasons

| Reason | Rows |
| --- | --- |
| confident_body | 19327 |
| confident_other_language | 8883 |
| weak_english_evidence | 300 |
| subject_supports_body | 41 |
| ambiguous_language | 33 |
| confident_short_body | 2 |
| supported_by_combined_text | 1 |

### Detected languages (all source rows)

| Language | Rows |
| --- | --- |
| en | 19670 |
| de | 8904 |
| es | 5 |
| pt | 4 |
| fr | 3 |
| pl | 1 |

## Method and limitations

- Primary evidence is the customer-written `body`; `subject` is used only to support borderline cases.
- Short English bodies are not automatically excluded: sufficiently strong evidence can retain them.
- Confident non-English bodies and substantial non-Latin text are excluded.
- Ambiguous records are excluded from the English-only pipeline; no manual review is performed.
- Lingua scores are relative confidence values, not calibrated probabilities.
- Thresholds are heuristics, not validated accuracy metrics. Sample-based language accuracy evaluation is recommended before model training.
- No missing values or duplicates are removed, and no original column is modified.
- `queue` and `priority` are future target labels, not language-detection features. Do not use `answer` as customer complaint text.

## Files and handoff

- Next input: `Data/Processed/english_candidates_Sara.csv` (19,371 rows, 23 columns: 16 original + 7 traceability and language-detection columns).
- Only this CSV and the present Markdown report are generated.
- Keep `source_row_id` to trace records back to the original dataset.
- Next team member should inspect and handle missing values/duplicates in their own preprocessing stage.

## Validation

| Check | Result |
| --- | --- |
| Every input row classified once | PASS |
| Category totals match input | PASS |
| English export contains English candidates only | PASS |
| All original values preserved | PASS |
| Confidence scores within [0, 1] | PASS |
| Original raw file unchanged | PASS |

**Overall validation: PASS**

Execution time: 145.1 seconds.
