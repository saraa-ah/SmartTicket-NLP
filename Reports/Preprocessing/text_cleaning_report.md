# Text Cleaning Report

**Project:** SmartTicket-NLP

**Stage:** 3 — Text Cleaning

**Input:** `Rerun_Results/Data/Processed/duplicates_missing_processed_Remas.csv` (canonical copy: `Data/Processed/duplicates_missing_processed_Remas.csv`)

**Output:** `Rerun_Results/Data/Processed/text_cleaning_processed_Safa.csv.gz` (differently named canonical file under `Data/Processed/`: `Data/Processed/text_cleaning_processed.csv_Safa.gz`)

## Dataset Overview

| Metric | Value |
|---|---:|
| Input Rows | 19,371 |
| Output Rows | 19,371 |
| Input Columns (16 original raw + 7 Stage 1 columns) | 23 |
| Output Columns | 26 |
| Added Columns | 3 |
| Removed Rows | 0 |
| Empty Original Subjects | 2,634 |
| Empty Cleaned Subjects | 2,634 |
| Empty Cleaned Bodies | 0 |
| Rows With Literal Escape Sequences (input) | 831 |
| Rows With HTML Line-Break Tags (input) | 438 |
| HTML Line-Break Tags Replaced | 1,427 |
| Compressed File Size | 4.99 MiB |

Empty subjects are kept as empty strings. `cleaned_text` is built from
subject and body, so no row has empty `cleaned_text`.

## Cleaning Operations

Operations are applied in this order to `subject` and `body`:

1. Case folding.
2. HTML line-break tag replacement: tags matching `<br\s*/?>` are
   replaced with a space. This includes `<br>`, `<br >`, `<br/>`,
   `<br />` and `<br  />`; a space after the slash is not accepted.
3. URL removal.
4. Email address removal.
5. Literal escaped newline, carriage return, and tab removal,
   including double-escaped forms such as `\\n`. The complete
   backslash run and following letter are replaced with a space.
6. Actual newline, carriage return, and tab normalization.
7. Whitespace normalization and trimming.

Then `cleaned_text` is created from `cleaned_subject` and `cleaned_body`.

Intentionally preserved:

- Punctuation (`? ! , . - _ / '`), digits, technical terms and error codes.
- Negation words (no stopword removal is performed).
- Anonymization placeholders (`<email>`, `<name>`, `<tel_num>`,
  `<acc_num>`) and other non-`<br>` angle-bracket tokens.
- Ordinary backslashes that are not part of escaped `\n`, `\r`
  or `\t` sequences.
- Original text columns, `source_row_id`, `queue` and `priority`.
- No rows removed; no duplicate or missing-value processing repeated.

Known limitations:

- Bare domain names such as `monday.com` are kept (not treated as URLs).
- Paragraph boundaries are not retained (they become single spaces).
- Any backslash run followed by `n`, `r` or `t` is treated as an
  escaped whitespace sequence. This can affect a hypothetical Windows
  path such as `c:\temp`, where `\t` is interpreted as a tab
  escape. Other backslashes are intentionally preserved.
- Validation checks for leftover escaped `\n`, `\r` and `\t`
  sequences; it does not require all backslashes to be absent.

## Placeholder Preservation

| Placeholder | Occurrences Before | Occurrences After |
|---|---:|---:|
| `<email>` | 2 | 2 |
| `<name>` | 12 | 12 |
| `<tel_num>` | 234 | 234 |
| `<acc_num>` | 60 | 60 |

## New Columns

- `cleaned_subject`
- `cleaned_body`
- `cleaned_text`

## Deferred Operations

The following operations are deferred to the next preprocessing stage:

- Tokenization
- Lemmatization
- Stemming
- Optional Stopword Removal

## Unit Tests

143 assertions ran and passed before data processing.
They cover the cleaning cases, idempotence, ordinary backslash
preservation, and consistency between the independent expected-content
validator and `clean_text()`. URL/email cases are excluded from the
validator-consistency comparison because their removal is intentional.

## Processing Validation

Checks below are independent of the cleaning regular expressions.
They use plain string operations and verify that no escaped `\n`,
`\r` or `\t` residue remains while allowing unrelated backslashes.
The content-preservation check re-derives expected text from raw input
and compares it with cleaned text for every row without a URL or email
(0 rows skipped because URLs and emails are
removed on purpose).

| Check | Result |
|---|---|
| Row count preserved | PASS |
| Original columns preserved | PASS |
| Source IDs unchanged | PASS |
| Queue labels unchanged | PASS |
| Priority labels unchanged | PASS |
| Exactly three columns added | PASS |
| No empty combined texts | PASS |
| cleaned_text equals cleaned_subject + cleaned_body | PASS |
| cleaned_subject: all values are strings | PASS |
| cleaned_subject: no escaped \n \r \t residue | PASS |
| cleaned_subject: no newline/CR/tab (actual) | PASS |
| cleaned_subject: only plain spaces as whitespace | PASS |
| cleaned_subject: no double spaces | PASS |
| cleaned_subject: no leading/trailing space | PASS |
| cleaned_subject: already case-folded | PASS |
| cleaned_subject: no <br> tags | PASS |
| cleaned_subject: no URLs | PASS |
| cleaned_subject: no email addresses | PASS |
| cleaned_body: all values are strings | PASS |
| cleaned_body: no escaped \n \r \t residue | PASS |
| cleaned_body: no newline/CR/tab (actual) | PASS |
| cleaned_body: only plain spaces as whitespace | PASS |
| cleaned_body: no double spaces | PASS |
| cleaned_body: no leading/trailing space | PASS |
| cleaned_body: already case-folded | PASS |
| cleaned_body: no <br> tags | PASS |
| cleaned_body: no URLs | PASS |
| cleaned_body: no email addresses | PASS |
| cleaned_text: all values are strings | PASS |
| cleaned_text: no escaped \n \r \t residue | PASS |
| cleaned_text: no newline/CR/tab (actual) | PASS |
| cleaned_text: only plain spaces as whitespace | PASS |
| cleaned_text: no double spaces | PASS |
| cleaned_text: no leading/trailing space | PASS |
| cleaned_text: already case-folded | PASS |
| cleaned_text: no <br> tags | PASS |
| cleaned_text: no URLs | PASS |
| cleaned_text: no email addresses | PASS |
| Content preserved (independent re-derivation) | PASS |
| Anonymization placeholders preserved | PASS |
| Non-<br> angle-bracket tokens preserved | PASS |
| Punctuation ? ! , . - _ / ' preserved | PASS |

## Saved File Validation

The saved file is re-read and compared with a fresh read of the input.
Original columns are also compared as text (`dtype=str`) to detect
changes in their textual representations.

| Check | Result |
|---|---|
| Saved row count | PASS |
| Saved column names | PASS |
| Saved Source IDs | PASS |
| Saved Queue labels | PASS |
| Saved Priority labels | PASS |
| All original columns saved (vs fresh input read) | PASS |
| Original columns identical as raw text (dtype=str) | PASS |
| Saved cleaned subject | PASS |
| Saved cleaned body | PASS |
| Saved cleaned text | PASS |
| Saved file has no empty cleaned_text | PASS |
| Saved cleaned_subject: all values are strings | PASS |
| Saved cleaned_subject: no escaped \n \r \t residue | PASS |
| Saved cleaned_subject: no newline/CR/tab (actual) | PASS |
| Saved cleaned_subject: only plain spaces as whitespace | PASS |
| Saved cleaned_subject: no double spaces | PASS |
| Saved cleaned_subject: no leading/trailing space | PASS |
| Saved cleaned_subject: already case-folded | PASS |
| Saved cleaned_subject: no <br> tags | PASS |
| Saved cleaned_subject: no URLs | PASS |
| Saved cleaned_subject: no email addresses | PASS |
| Saved cleaned_body: all values are strings | PASS |
| Saved cleaned_body: no escaped \n \r \t residue | PASS |
| Saved cleaned_body: no newline/CR/tab (actual) | PASS |
| Saved cleaned_body: only plain spaces as whitespace | PASS |
| Saved cleaned_body: no double spaces | PASS |
| Saved cleaned_body: no leading/trailing space | PASS |
| Saved cleaned_body: already case-folded | PASS |
| Saved cleaned_body: no <br> tags | PASS |
| Saved cleaned_body: no URLs | PASS |
| Saved cleaned_body: no email addresses | PASS |
| Saved cleaned_text: all values are strings | PASS |
| Saved cleaned_text: no escaped \n \r \t residue | PASS |
| Saved cleaned_text: no newline/CR/tab (actual) | PASS |
| Saved cleaned_text: only plain spaces as whitespace | PASS |
| Saved cleaned_text: no double spaces | PASS |
| Saved cleaned_text: no leading/trailing space | PASS |
| Saved cleaned_text: already case-folded | PASS |
| Saved cleaned_text: no <br> tags | PASS |
| Saved cleaned_text: no URLs | PASS |
| Saved cleaned_text: no email addresses | PASS |

## File Size Validation

**Compressed Size:** 4.99 MiB

**GitHub Status:** Within GitHub web upload limit

## Reproducibility

The file is written with `\n` line endings (independent of the
operating system) and a fixed gzip timestamp. All CSV columns are read as
text (`dtype=str`) so floating-point metadata is not parsed and reformatted
during this pass-through stage. The saved original columns are compared
with the input as raw text. Re-running with the same input and compatible
pandas/zlib versions should produce the same output bytes. The CSV is
saved with a UTF-8 BOM; read it with `encoding="utf-8-sig"`.

| File | SHA-256 |
|---|---|
| Input CSV | `35f3d077a2e4ced48ab249d17173a2e0879a9ccf99c42b273e7104fbfb477c74` |
| Output (compressed) | `48f0e271e295701d0bdb369e60c93fe264eeee16de7e3dde54940bbe62c4402b` |

## Modeling Notes

Use `cleaned_text` as an optional input for subsequent NLP feature engineering.

The `source_row_id` column is preserved for tracking purposes only.

The `queue` and `priority` columns remain unchanged and will be used
as target labels.

Do not use `answer` as a predictive input if it contains information
generated after ticket handling.

If stopword removal is applied later, do not remove negation words.

Compare preprocessing choices using validation data before model selection.

## Final Status

**Unit Tests: PASSED**

**Text Cleaning: PASSED**

**Data Preservation: PASSED**

**Saved File Validation: PASSED**
