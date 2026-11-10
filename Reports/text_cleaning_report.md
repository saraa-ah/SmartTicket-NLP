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
2. HTML line-break tag replacement: `<br>`, `<br/>` and `<br />`
   are replaced with a space (new in this version).
3. URL removal.
4. Email address removal.
5. Literal escaped newline, carriage return, and tab removal,
   including double-escaped forms such as `\\n` (the backslash
   run is removed together with the letter, so no stray backslash
   remains).
6. Actual newline, carriage return, and tab normalization.
7. Whitespace normalization and trimming.

Then `cleaned_text` is created from `cleaned_subject` and `cleaned_body`.

Intentionally preserved:

- Punctuation (`? ! , . - _ / '`), digits, technical terms and error codes.
- Negation words (no stopword removal is performed).
- Anonymization placeholders (`<email>`, `<name>`, `<tel_num>`,
  `<acc_num>`) and any other non-`<br>` angle-bracket token.
- Original text columns, `source_row_id`, `queue` and `priority`.
- No rows removed; no duplicate or missing-value processing repeated.

Known limitations:

- Bare domain names such as `monday.com` are kept (not treated as URLs).
- Paragraph boundaries are not retained (they become single spaces).
- Any backslash followed by `n`, `r` or `t` is treated as an escape
  sequence, including in a hypothetical Windows path such as `c:\temp`.
  The dataset contains no such paths (the independent check below would
  fail if any backslash remained).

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

The following operations are deferred
to the next preprocessing stage:

- Tokenization
- Lemmatization
- Stemming
- Optional Stopword Removal

## Unit Tests

86 assertions on `clean_text` ran and passed before any data was processed.
They cover literal `\n`, `\r` and `\t`, double and triple-escaped
sequences, actual newline, carriage return and tab characters, mixed
sequences, repeated, leading and trailing whitespace, non-breaking space,
empty, `None`, NaN and non-string input, `<br>` variants, placeholders,
URLs, emails, bare domains, error codes, numbers, punctuation, negations,
case folding, and idempotence (cleaning twice equals cleaning once).

## Processing Validation

Checks below are independent of the cleaning regular expressions: they use
plain string operations (`in`, `count`, `replace`, `split`, `isspace`).
The content-preservation check re-derives the expected text from the raw
input and compares it with the cleaned text for every row that has no URL
or email (0 rows skipped because URLs and emails
are removed on purpose).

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
| cleaned_subject: no backslash | PASS |
| cleaned_subject: no newline/CR/tab (actual) | PASS |
| cleaned_subject: only plain spaces as whitespace | PASS |
| cleaned_subject: no double spaces | PASS |
| cleaned_subject: no leading/trailing space | PASS |
| cleaned_subject: already case-folded | PASS |
| cleaned_subject: no <br> tags | PASS |
| cleaned_subject: no URLs | PASS |
| cleaned_subject: no email addresses | PASS |
| cleaned_body: all values are strings | PASS |
| cleaned_body: no backslash | PASS |
| cleaned_body: no newline/CR/tab (actual) | PASS |
| cleaned_body: only plain spaces as whitespace | PASS |
| cleaned_body: no double spaces | PASS |
| cleaned_body: no leading/trailing space | PASS |
| cleaned_body: already case-folded | PASS |
| cleaned_body: no <br> tags | PASS |
| cleaned_body: no URLs | PASS |
| cleaned_body: no email addresses | PASS |
| cleaned_text: all values are strings | PASS |
| cleaned_text: no backslash | PASS |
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

The saved file is re-read and compared with a fresh read of the input file
(not only with in-memory objects).

| Check | Result |
|---|---|
| Saved row count | PASS |
| Saved column names | PASS |
| Saved Source IDs | PASS |
| Saved Queue labels | PASS |
| Saved Priority labels | PASS |
| All original columns saved (vs fresh input read) | PASS |
| Saved cleaned subject | PASS |
| Saved cleaned body | PASS |
| Saved cleaned text | PASS |
| Saved file has no empty cleaned_text | PASS |
| Saved cleaned_subject: all values are strings | PASS |
| Saved cleaned_subject: no backslash | PASS |
| Saved cleaned_subject: no newline/CR/tab (actual) | PASS |
| Saved cleaned_subject: only plain spaces as whitespace | PASS |
| Saved cleaned_subject: no double spaces | PASS |
| Saved cleaned_subject: no leading/trailing space | PASS |
| Saved cleaned_subject: already case-folded | PASS |
| Saved cleaned_subject: no <br> tags | PASS |
| Saved cleaned_subject: no URLs | PASS |
| Saved cleaned_subject: no email addresses | PASS |
| Saved cleaned_body: all values are strings | PASS |
| Saved cleaned_body: no backslash | PASS |
| Saved cleaned_body: no newline/CR/tab (actual) | PASS |
| Saved cleaned_body: only plain spaces as whitespace | PASS |
| Saved cleaned_body: no double spaces | PASS |
| Saved cleaned_body: no leading/trailing space | PASS |
| Saved cleaned_body: already case-folded | PASS |
| Saved cleaned_body: no <br> tags | PASS |
| Saved cleaned_body: no URLs | PASS |
| Saved cleaned_body: no email addresses | PASS |
| Saved cleaned_text: all values are strings | PASS |
| Saved cleaned_text: no backslash | PASS |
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

The file is written with `\n` line endings (independent of the operating
system) and a fixed gzip timestamp, so re-running the script on the same
input with the same pandas/zlib versions produces identical bytes. The CSV is saved with a UTF-8 BOM; read it with
`encoding="utf-8-sig"`.

| File | SHA-256 |
|---|---|
| Input CSV | `c9b87477982696beb30613d792a8e4ecca8848cbd1e9f0cf6841b1e8fb035f18` |
| Output (compressed) | `558287da304e63c9dd32e57e4cf70a6bb87493fee545c77b9468851c245eae7f` |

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

If stopword removal is applied later, do not remove negation words.

Compare preprocessing choices using
validation data before model selection.

## Final Status

**Unit Tests: PASSED**

**Text Cleaning: PASSED**

**Data Preservation: PASSED**

**Saved File Validation: PASSED**
