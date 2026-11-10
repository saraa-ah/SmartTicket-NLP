# Text Cleaning Report

**Project:** SmartTicket-NLP

**Stage:** 3 — Text Cleaning

**Input:** `Data/Processed/duplicates_missing_processed.csv`

**Output:** `Data/Processed/text_cleaning_processed.csv.gz`

## Dataset Overview

| Metric | Value |
|---|---:|
| Input Rows | 19,371 |
| Output Rows | 19,371 |
| Original Columns | 23 |
| Output Columns | 26 |
| Added Columns | 3 |
| Removed Rows | 0 |
| Empty Original Subjects | 2,634 |
| Empty Cleaned Subjects | 2,634 |
| Compressed File Size | 5.00 MiB |

## Cleaning Operations

- Case folding.
- URL removal.
- Email address removal.
- Literal escaped newline, carriage return, and tab removal.
- Actual newline, carriage return, and tab normalization.
- Whitespace normalization and trimming.
- Subject and body cleaning.
- Combination of cleaned subject and body.
- Preservation of technical punctuation and digits.
- Preservation of negation words.
- Preservation of original text columns.
- Preservation of source_row_id.
- Preservation of queue and priority labels.
- No rows removed.
- No duplicate or missing-value processing repeated.

## New Columns

- `cleaned_subject`
- `cleaned_body`
- `cleaned_text`

## Deferred Operations

The following operations are deferred
to the next preprocessing stage:

- Tokenization
- Lemmatization
- Optional Stopword Removal

## Processing Validation

| Check | Result |
|---|---|
| Row count preserved | PASS |
| Original columns preserved | PASS |
| Source IDs unchanged | PASS |
| Queue labels unchanged | PASS |
| Priority labels unchanged | PASS |
| Exactly three columns added | PASS |
| No null cleaned text | PASS |
| No empty combined texts | PASS |
| No repeated whitespace | PASS |
| Cleaning consistency | PASS |
| No escaped whitespace sequences | PASS |
| No actual newline or tab characters | PASS |
| No URLs in cleaned text | PASS |
| No emails in cleaned text | PASS |
| Cleaned subject consistency | PASS |
| Cleaned body consistency | PASS |

## Saved File Validation

| Check | Result |
|---|---|
| Saved row count | PASS |
| Saved column names | PASS |
| Saved Source IDs | PASS |
| Saved Queue labels | PASS |
| Saved Priority labels | PASS |
| Saved cleaned subject | PASS |
| Saved cleaned body | PASS |
| Saved cleaned text | PASS |
| All original columns saved | PASS |
| No escaped whitespace in saved text | PASS |
| No actual newlines in saved text | PASS |

## File Size Validation

**Compressed Size:** 5.00 MiB

**GitHub Status:** Within GitHub web upload limit

## Modeling Notes

Use `cleaned_text` as an optional input
for subsequent NLP feature engineering.

The `source_row_id` column is preserved
for tracking purposes only.

The `queue` and `priority` columns remain
unchanged and will be used as target labels.

Do not use `answer` as a predictive input
if it contains information generated
after ticket handling.

Compare preprocessing choices using
validation data before model selection.

## Final Status

**Text Cleaning: PASSED**

**Data Preservation: PASSED**

**Saved File Validation: PASSED**
