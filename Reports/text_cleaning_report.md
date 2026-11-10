# Text Cleaning Report

**Project:** SmartTicket-NLP  
**Stage:** 3 — Text Cleaning  
**Input:** `Data/Processed/duplicates_missing_processed.csv`  
**Output:** `Data/Processed/text_cleaning_processed.csv`

## Dataset overview

| Metric | Value |
|---|---:|
| Input rows | 19,371 |
| Output rows | 19,371 |
| Original columns | 23 |
| Output columns | 26 |
| Empty original subjects | 2,634 |
| Empty cleaned subjects | 2,634 |

## Cleaning operations

- Case folding (lowercase-like Unicode normalization).
- Removal of URLs and email addresses from the new cleaned text columns.
- Whitespace normalization and trimming.
- Preservation of original `subject`, `body`, labels, IDs and all metadata.
- Creation of `cleaned_subject`, `cleaned_body`, and `cleaned_text`.
- Technical punctuation (e.g., `C++`, `C#`, `.NET`) and digits are retained.
- No rows are removed and no duplicate or missing-value processing is repeated.

**Deferred to the next stage:** tokenization, lemmatization and any optional stopword filtering. Negation words are retained.

## Processing validation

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

## Saved-file validation

| Check | Result |
|---|---|
| Saved row count | PASS |
| Saved column names | PASS |
| Saved IDs | PASS |
| Saved queue labels | PASS |
| Saved priority labels | PASS |
| Saved cleaned text | PASS |

**Status:** PASSED

## Modeling notes

Use `cleaned_text` as an optional text input for later feature engineering. Do not use `answer` as a predictive input if it is generated after ticket handling. Compare preprocessing choices on validation data; do not assume aggressive cleaning improves every model.
