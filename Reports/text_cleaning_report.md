# Text Cleaning Report

*Project:* SmartTicket-NLP

*Stage:* 3 - Text Cleaning

*Input:* Data/Processed/duplicates_missing_processed.csv

*Output:* Data/Processed/text_cleaning_processed.csv.gz

## Dataset Overview

| Metric | Value |
|---|---:|
| Input Rows | 19,371 |
| Output Rows | 19,371 |
| Original Columns | 23 |
| Output Columns | 26 |
| Empty Original Subjects | 2,634 |
| Empty Cleaned Subjects | 2,634 |
| Removed Rows | 0 |
| Compressed File Size | 5.00 MiB |

## Cleaning Operations

- Case folding.
- URL removal.
- Email address removal.
- Whitespace normalization.
- Escaped newline/tab removal (`\n`, `\r`, `\t`).
- Leading and trailing whitespace removal.
- Subject and body cleaning.
- Subject and body combination.
- Preservation of technical punctuation and digits.
- Preservation of negation words.
- Preservation of original text columns.
- Preservation of queue and priority labels.
- Preservation of source_row_id.
- No rows removed.

## New Columns

- cleaned_subject
- cleaned_body
- cleaned_text

## Deferred Operations

The following operations will be performed
in the next preprocessing stage:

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
| No null cleaned text | PASS |
| No empty combined texts | PASS |
| No repeated whitespace | PASS |

## Saved File Validation

| Check | Result |
|---|---|
| Saved row count | PASS |
| Saved column names | PASS |
| Saved Source IDs | PASS |
| Saved Queue labels | PASS |
| Saved Priority labels | PASS |
| Saved cleaned text | PASS |

## File Size Validation

*Compressed Size:* 5.00 MiB

*GitHub Status:* Within GitHub web upload limit

## Modeling Notes

The cleaned_text column can be used
for subsequent NLP feature engineering.

The source_row_id column is preserved
for tracking purposes only.

The queue and priority columns remain
unchanged and will be used as target labels.

The answer column should not be used
as a predictive input if it contains
information generated after ticket handling.

## Final Status

*Text Cleaning: PASSED*

*Data Preservation: PASSED*

*Saved File Validation: PASSED*
