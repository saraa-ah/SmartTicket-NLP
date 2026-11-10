
"""
SmartTicket-NLP | Stage 3: Text Cleaning

Input:
    Data/Processed/duplicates_missing_processed.csv

Outputs:
    Data/Processed/text_cleaning_processed.csv.gz
    Reports/text_cleaning_report.md

Run:
    python Preprocessing/Text_Cleaning_Safa.py

Requires:
    pandas

Tokenization, Lemmatization, and Stopword Removal
are deferred to the next stage.
"""

from pathlib import Path
import re
import pandas as pd


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT / "Data" / "Processed"
    / "duplicates_missing_processed.csv"
)

OUTPUT = (
    ROOT / "Data" / "Processed"
    / "text_cleaning_processed.csv.gz"
)

REPORT = ROOT / "Reports" / "text_cleaning_report.md"

TEXT_COLUMNS = ("subject", "body")
LABEL_COLUMNS = ("queue", "priority")

NEW_COLUMNS = (
    "cleaned_subject",
    "cleaned_body",
    "cleaned_text"
)


# ==================================================
# 2. REGULAR EXPRESSIONS
# ==================================================

URL_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+"
)

EMAIL_RE = re.compile(
    r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
)

ESCAPED_WHITESPACE_RE = re.compile(r"\\[nrt]")

SPACE_RE = re.compile(r"\s+")


# ==================================================
# 3. TEXT CLEANING FUNCTION
# ==================================================

def clean_text(value):

    if pd.isna(value):
        return ""

    text = str(value).casefold()

    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)

    # Remove literal escaped newline, carriage return, tab
    text = ESCAPED_WHITESPACE_RE.sub(" ", text)

    # Remove actual newline, carriage return, tab
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\t", " ")

    # Normalize whitespace
    text = SPACE_RE.sub(" ", text).strip()

    return text


# ==================================================
# 4. INPUT VALIDATION
# ==================================================

def validate_input(df):

    required = set(
        TEXT_COLUMNS
        + LABEL_COLUMNS
        + ("source_row_id",)
    )

    missing = sorted(required.difference(df.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.columns.duplicated().any():
        raise ValueError(
            "Dataset contains duplicate column names."
        )

    if df["source_row_id"].isna().any():
        raise ValueError(
            "source_row_id contains missing values."
        )

    if not df["source_row_id"].is_unique:
        raise ValueError(
            "source_row_id contains duplicate values."
        )

    if df[list(TEXT_COLUMNS)].eq("").all(axis=1).any():
        raise ValueError(
            "Some tickets have no subject or body."
        )

    if df[list(LABEL_COLUMNS)].eq("").any().any():
        raise ValueError(
            "Queue or priority contains empty values."
        )

    existing = [
        col for col in NEW_COLUMNS
        if col in df.columns
    ]

    if existing:
        raise ValueError(
            f"Input already contains cleaned columns: {existing}"
        )


# ==================================================
# 5. FILE SIZE FUNCTION
# ==================================================

def get_file_size_mib(path):
    return path.stat().st_size / (1024 * 1024)


# ==================================================
# 6. MAIN PROCESSING
# ==================================================

def main():

    print("=" * 55)
    print("SMARTTICKET-NLP | STAGE 3: TEXT CLEANING")
    print("=" * 55)

    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Input file not found: {INPUT}"
        )

    df = pd.read_csv(
        INPUT,
        encoding="utf-8-sig",
        low_memory=False,
        keep_default_na=False
    )

    validate_input(df)

    original = df.copy(deep=True)
    original_columns = list(df.columns)
    original_count = len(df)

    print(f"\nInput rows: {original_count:,}")
    print(f"Original columns: {len(original_columns)}")

    # ==================================================
    # 7. CLEAN SUBJECT AND BODY
    # ==================================================

    for col in TEXT_COLUMNS:
        df[f"cleaned_{col}"] = df[col].map(clean_text)

    df["cleaned_text"] = (
        df["cleaned_subject"]
        + " "
        + df["cleaned_body"]
    ).str.strip()

    # ==================================================
    # 8. PROCESSING VALIDATION
    # ==================================================

    expected_combined = (
        df["cleaned_subject"]
        + " "
        + df["cleaned_body"]
    ).str.strip()

    cleaned_columns = list(NEW_COLUMNS)

    checks = {

        "Row count preserved":
            len(df) == original_count,

        "Original columns preserved":
            df[original_columns].equals(original),

        "Source IDs unchanged":
            df["source_row_id"].equals(
                original["source_row_id"]
            ),

        "Queue labels unchanged":
            df["queue"].equals(original["queue"]),

        "Priority labels unchanged":
            df["priority"].equals(original["priority"]),

        "Exactly three columns added":
            (
                len(df.columns) == len(original_columns) + 3
                and list(df.columns[-3:]) == cleaned_columns
            ),

        "No null cleaned text":
            df[cleaned_columns].notna().all().all(),

        "No empty combined texts":
            df["cleaned_text"].ne("").all(),

        "No repeated whitespace":
            not df["cleaned_text"].str.contains(
                r"\s{2,}",
                regex=True
            ).any(),

        "Cleaning consistency":
            df["cleaned_text"].equals(expected_combined),

        "No escaped whitespace sequences":
            not df["cleaned_text"].str.contains(
                ESCAPED_WHITESPACE_RE
            ).any(),

        "No actual newline or tab characters":
            not df["cleaned_text"].str.contains(
                r"[\n\r\t]",
                regex=True
            ).any(),

        "No URLs in cleaned text":
            not df["cleaned_text"].str.contains(
                URL_RE
            ).any(),

        "No emails in cleaned text":
            not df["cleaned_text"].str.contains(
                EMAIL_RE
            ).any(),

        "Cleaned subject consistency":
            df["cleaned_subject"].equals(
                original["subject"].map(clean_text)
            ),

        "Cleaned body consistency":
            df["cleaned_body"].equals(
                original["body"].map(clean_text)
            )
    }

    print("\nProcessing Validation:")

    for name, passed in checks.items():
        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"Cleaning validation failed: {failures}"
        )

    # ==================================================
    # 9. SAVE COMPRESSED DATASET
    # ==================================================

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig",
        compression="gzip"
    )

    print("\nCompressed dataset saved successfully.")

    # ==================================================
    # 10. SAVED FILE VALIDATION
    # ==================================================

    saved = pd.read_csv(
        OUTPUT,
        encoding="utf-8-sig",
        compression="gzip",
        low_memory=False,
        keep_default_na=False
    )

    save_checks = {

        "Saved row count":
            len(saved) == len(df),

        "Saved column names":
            list(saved.columns) == list(df.columns),

        "Saved Source IDs":
            saved["source_row_id"].equals(
                df["source_row_id"]
            ),

        "Saved Queue labels":
            saved["queue"].equals(df["queue"]),

        "Saved Priority labels":
            saved["priority"].equals(df["priority"]),

        "Saved cleaned subject":
            saved["cleaned_subject"].equals(
                df["cleaned_subject"]
            ),

        "Saved cleaned body":
            saved["cleaned_body"].equals(
                df["cleaned_body"]
            ),

        "Saved cleaned text":
            saved["cleaned_text"].equals(
                df["cleaned_text"]
            ),

        "All original columns saved":
            saved[original_columns].equals(
                original.reset_index(drop=True)
            ),

        "No escaped whitespace in saved text":
            not saved["cleaned_text"].str.contains(
                ESCAPED_WHITESPACE_RE
            ).any(),

        "No actual newlines in saved text":
            not saved["cleaned_text"].str.contains(
                r"[\n\r\t]",
                regex=True
            ).any()
    }

    print("\nSaved File Validation:")

    for name, passed in save_checks.items():
        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    failed_save = [
        name
        for name, passed in save_checks.items()
        if not passed
    ]

    if failed_save:
        raise AssertionError(
            f"Saved-file validation failed: {failed_save}"
        )

    # ==================================================
    # 11. FILE SIZE VALIDATION
    # ==================================================

    file_size = get_file_size_mib(OUTPUT)

    print("\nFile Size Information:")

    print(
        f"Compressed file size: {file_size:.2f} MiB"
    )

    if file_size <= 25:
        size_status = "Within GitHub web upload limit"
        print("Size Check: PASS")

    elif file_size <= 100:
        size_status = "Use Git from VS Code"
        print("Size Check: WARNING")

    else:
        size_status = "Exceeds normal GitHub Git limit"
        print("Size Check: FAILED")

    # ==================================================
    # 12. GENERATE REPORT
    # ==================================================

    check_table = "\n".join(
        f"| {name} | PASS |"
        for name in checks
    )

    saved_table = "\n".join(
        f"| {name} | PASS |"
        for name in save_checks
    )

    empty_original_subjects = int(
        original["subject"].eq("").sum()
    )

    empty_cleaned_subjects = int(
        df["cleaned_subject"].eq("").sum()
    )

    report = f"""# Text Cleaning Report

**Project:** SmartTicket-NLP

**Stage:** 3 — Text Cleaning

**Input:** `Data/Processed/duplicates_missing_processed.csv`

**Output:** `Data/Processed/text_cleaning_processed.csv.gz`

## Dataset Overview

| Metric | Value |
|---|---:|
| Input Rows | {original_count:,} |
| Output Rows | {len(df):,} |
| Original Columns | {len(original_columns)} |
| Output Columns | {len(df.columns)} |
| Added Columns | {len(NEW_COLUMNS)} |
| Removed Rows | {original_count - len(df)} |
| Empty Original Subjects | {empty_original_subjects:,} |
| Empty Cleaned Subjects | {empty_cleaned_subjects:,} |
| Compressed File Size | {file_size:.2f} MiB |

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
{check_table}

## Saved File Validation

| Check | Result |
|---|---|
{saved_table}

## File Size Validation

**Compressed Size:** {file_size:.2f} MiB

**GitHub Status:** {size_status}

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
"""

    REPORT.write_text(
        report,
        encoding="utf-8"
    )

    # ==================================================
    # 13. FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 55)
    print("STAGE 3 TEXT CLEANING: COMPLETED")
    print("=" * 55)

    print(f"Rows preserved: {len(df):,}")
    print(f"Original columns: {len(original_columns)}")
    print(f"Output columns: {len(df.columns)}")
    print(f"Added columns: {len(NEW_COLUMNS)}")
    print(f"Compressed file size: {file_size:.2f} MiB")

    print(f"\nOutput: {OUTPUT}")
    print(f"Report: {REPORT}")

    print("\nAll validations: PASS")


if __name__ == "__main__":
    main()
