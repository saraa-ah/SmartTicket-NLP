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

Note:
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
    ROOT
    / "Data"
    / "Processed"
    / "duplicates_missing_processed.csv"
)

OUTPUT = (
    ROOT
    / "Data"
    / "Processed"
    / "text_cleaning_processed.csv.gz"
)

REPORT = (
    ROOT
    / "Reports"
    / "text_cleaning_report.md"
)

TEXT_COLUMNS = ("subject", "body")
LABEL_COLUMNS = ("queue", "priority")


# ==================================================
# 2. REGULAR EXPRESSIONS
# ==================================================

URL_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+"
)

EMAIL_RE = re.compile(
    r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
)

# تعبير منظم شامل لإزالة الرموز النصية للأسطر الجديدة والمسافات الزائدة
WHITESPACE_RE = re.compile(r"[\n\r\t]+|\\n|\\r|\\t")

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

    # إزالة رموز الأسطر والمسافات الخاصة والشرطات المائلة الحرفية
    text = WHITESPACE_RE.sub(" ", text)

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

    if df[list(TEXT_COLUMNS)].isna().all(axis=1).any():
        raise ValueError(
            "Some tickets have no subject or body."
        )

    if df[list(LABEL_COLUMNS)].isna().any().any():
        raise ValueError(
            "Queue or priority contains missing values."
        )


# ==================================================
# 5. FILE SIZE FUNCTION
# ==================================================

def get_file_size_mb(path):

    size_bytes = path.stat().st_size

    size_mib = size_bytes / (1024 * 1024)

    return size_mib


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

    # Read Stage 2 output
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

    print(f"\nInput records: {original_count:,}")
    print(f"Original columns: {len(original_columns)}")

    # ==================================================
    # 7. CLEAN SUBJECT AND BODY
    # ==================================================

    for col in TEXT_COLUMNS:

        df[f"cleaned_{col}"] = df[col].map(clean_text)

    # Combine cleaned subject and body
    df["cleaned_text"] = (
        df["cleaned_subject"]
        + " "
        + df["cleaned_body"]
    ).str.strip()

    # ==================================================
    # 8. PROCESSING VALIDATION
    # ==================================================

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

        "No null cleaned text":
            df[
                [
                    "cleaned_subject",
                    "cleaned_body",
                    "cleaned_text"
                ]
            ].notna().all().all(),

        "No empty combined texts":
            df["cleaned_text"].ne("").all(),

        "No repeated whitespace":
            not df["cleaned_text"].str.contains(
                r"\s{2}",
                regex=True
            ).any()
    }

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"Cleaning validation failed: {failures}"
        )

    print("\nProcessing Validation:")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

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
    # 10. VALIDATE SAVED DATASET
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
            saved["source_row_id"].astype(str).equals(
                df["source_row_id"].astype(str)
            ),

        "Saved Queue labels":
            saved["queue"].astype(str).equals(
                df["queue"].astype(str)
            ),

        "Saved Priority labels":
            saved["priority"].astype(str).equals(
                df["priority"].astype(str)
            ),

        "Saved cleaned text":
            saved["cleaned_text"].equals(
                df["cleaned_text"]
            )
    }

    failed_save = [
        name
        for name, passed in save_checks.items()
        if not passed
    ]

    if failed_save:
        raise AssertionError(
            f"Saved-file validation failed: {failed_save}"
        )

    print("\nSaved File Validation:")

    for name, passed in save_checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    # ==================================================
    # 11. CHECK FILE SIZE
    # ==================================================

    file_size = get_file_size_mb(OUTPUT)

    print("\nFile Size Information:")

    print(f"Compressed file size: {file_size:.2f} MiB")

    if file_size <= 25:

        size_status = "Within GitHub web upload limit"

        print("Size Check: PASS")

        print(
            "File is within the GitHub web upload limit."
        )

    elif file_size <= 100:

        size_status = "Use Git from VS Code"

        print("Size Check: WARNING")

        print(
            "File exceeds the web upload limit."
        )

        print(
            "Use Git from VS Code to upload."
        )

    else:

        size_status = "Exceeds normal GitHub Git limit"

        print("Size Check: FAILED")

        print(
            "File exceeds 100 MiB."
        )

        print(
            "Consider Git LFS or external storage."
        )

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

*Project:* SmartTicket-NLP

*Stage:* 3 - Text Cleaning

*Input:* Data/Processed/duplicates_missing_processed.csv

*Output:* Data/Processed/text_cleaning_processed.csv.gz

## Dataset Overview

| Metric | Value |
|---|---:|
| Input Rows | {original_count:,} |
| Output Rows | {len(df):,} |
| Original Columns | {len(original_columns)} |
| Output Columns | {len(df.columns)} |
| Empty Original Subjects | {empty_original_subjects:,} |
| Empty Cleaned Subjects | {empty_cleaned_subjects:,} |
| Removed Rows | {original_count - len(df)} |
| Compressed File Size | {file_size:.2f} MiB |

## Cleaning Operations

- Case folding.
- URL removal.
- Email address removal.
- Whitespace normalization.
- Escaped newline/tab removal (`\\n`, `\\r`, `\\t`).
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
{check_table}

## Saved File Validation

| Check | Result |
|---|---|
{saved_table}

## File Size Validation

*Compressed Size:* {file_size:.2f} MiB

*GitHub Status:* {size_status}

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

    print(f"Compressed file size: {file_size:.2f} MiB")

    print(f"\nOutput: {OUTPUT}")

    print(f"Report: {REPORT}")

    print("\nAll validations: PASS")


if __name__ == "__main__":
    main()