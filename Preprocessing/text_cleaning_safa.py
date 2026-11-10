"""SmartTicket-NLP | Stage 3: Text Cleaning (no tokenization or lemmatization).

Input:   Data/Processed/duplicates_missing_processed.csv
Outputs: Data/Processed/text_cleaning_processed.csv
         Reports/text_cleaning_report.md
Run:     python Preprocessing/text_cleaning.py
Requires: pandas
"""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / 'Data' / 'Processed' / 'duplicates_missing_processed.csv'
OUTPUT = ROOT / 'Data' / 'Processed' / 'text_cleaning_processed.csv'
REPORT = ROOT / 'Reports' / 'text_cleaning_report.md'
TEXT_COLUMNS = ('subject', 'body')
LABEL_COLUMNS = ('queue', 'priority')

URL_RE = re.compile(r'(?i)\b(?:https?://|www\.)\S+')
EMAIL_RE = re.compile(r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b')
SPACE_RE = re.compile(r'\s+')
# Keep punctuation meaningful in technical terms: C++, C#, .NET, node.js, etc.
# Also keep digits and negations, which can matter for routing/priority.


def clean_text(value):
    if pd.isna(value):
        return ''
    text = str(value).casefold()
    text = URL_RE.sub(' ', text)
    text = EMAIL_RE.sub(' ', text)
    text = SPACE_RE.sub(' ', text).strip()
    return text


def validate_input(df):
    required = set(TEXT_COLUMNS + LABEL_COLUMNS + ('source_row_id',))
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    if df.empty or df.columns.duplicated().any():
        raise ValueError('Dataset is empty or contains duplicate column names.')
    if df['source_row_id'].isna().any() or not df['source_row_id'].is_unique:
        raise ValueError('source_row_id must be complete and unique.')
    if df[list(TEXT_COLUMNS)].isna().all(axis=1).any():
        raise ValueError('Input contains tickets without both subject and body.')


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(f'Input not found: {INPUT}')
    df = pd.read_csv(INPUT, encoding='utf-8-sig', low_memory=False, keep_default_na=False)
    validate_input(df)
    original = df.copy(deep=True)
    original_columns = list(df.columns)
    original_count = len(df)

    # Preserve original text, labels and metadata. Add cleaned columns only.
    for col in TEXT_COLUMNS:
        df[f'cleaned_{col}'] = df[col].map(clean_text)

    # Combine subject and body without discarding either original field.
    df['cleaned_text'] = (
        df['cleaned_subject'] + ' ' + df['cleaned_body']
    ).str.strip()

    checks = {
        'Row count preserved': len(df) == original_count,
        'Original columns preserved': df[original_columns].equals(original),
        'Source IDs unchanged': df['source_row_id'].equals(original['source_row_id']),
        'Queue labels unchanged': df['queue'].equals(original['queue']),
        'Priority labels unchanged': df['priority'].equals(original['priority']),
        'No null cleaned text': df[['cleaned_subject', 'cleaned_body', 'cleaned_text']].notna().all().all(),
        'No empty combined texts': df['cleaned_text'].ne('').all(),
        'No repeated whitespace': not df['cleaned_text'].str.contains(r'\s{2,}', regex=True).any(),
    }
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise AssertionError(f'Cleaning validation failed: {failures}')

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False, encoding='utf-8-sig')

    # Validate the actual saved file, not just the in-memory DataFrame.
    saved = pd.read_csv(OUTPUT, encoding='utf-8-sig', low_memory=False, keep_default_na=False)
    save_checks = {
        'Saved row count': len(saved) == len(df),
        'Saved column names': list(saved.columns) == list(df.columns),
        'Saved IDs': saved['source_row_id'].astype(str).equals(df['source_row_id'].astype(str)),
        'Saved queue labels': saved['queue'].astype(str).equals(df['queue'].astype(str)),
        'Saved priority labels': saved['priority'].astype(str).equals(df['priority'].astype(str)),
        'Saved cleaned text': saved['cleaned_text'].equals(df['cleaned_text']),
    }
    failed_save = [name for name, passed in save_checks.items() if not passed]
    if failed_save:
        raise AssertionError(f'Saved-file validation failed: {failed_save}')

    check_table = '\n'.join(f'| {name} | PASS |' for name in checks)
    saved_table = '\n'.join(f'| {name} | PASS |' for name in save_checks)
    report = f'''# Text Cleaning Report

**Project:** SmartTicket-NLP  
**Stage:** 3 — Text Cleaning  
**Input:** `Data/Processed/duplicates_missing_processed.csv`  
**Output:** `Data/Processed/text_cleaning_processed.csv`

## Dataset overview

| Metric | Value |
|---|---:|
| Input rows | {original_count:,} |
| Output rows | {len(df):,} |
| Original columns | {len(original_columns)} |
| Output columns | {len(df.columns)} |
| Empty original subjects | {int(original['subject'].eq('').sum()):,} |
| Empty cleaned subjects | {int(df['cleaned_subject'].eq('').sum()):,} |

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
{check_table}

## Saved-file validation

| Check | Result |
|---|---|
{saved_table}

**Status:** PASSED

## Modeling notes

Use `cleaned_text` as an optional text input for later feature engineering. Do not use `answer` as a predictive input if it is generated after ticket handling. Compare preprocessing choices on validation data; do not assume aggressive cleaning improves every model.
'''
    REPORT.write_text(report, encoding='utf-8')
    print('STAGE 3 TEXT CLEANING: COMPLETED')
    print(f'Rows preserved: {len(df):,}')
    print(f'Output: {OUTPUT}')
    print(f'Report: {REPORT}')
    print('All validations: PASS')


if __name__ == '__main__':
    main()


