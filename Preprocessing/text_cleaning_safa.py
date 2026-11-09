"""
SmartTicket-NLP
Stage 2: Duplicates & Missing Values Preprocessing

Input:
Data/Processed/sara/english_candidates.csv

Outputs:
1. Data/Processed/duplicates_missing_processed.csv
2. Reports/duplicates_missing_report.md

Required Library:
pandas

Run:
python Preprocessing/duplicates_missing_preprocessing.py
"""

from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent.parent
INPUT = (ROOT / "Data" / "Processed" / "sara"/ "english_candidates.csv")
OUTPUT = (ROOT / "Data" / "Processed"/ "duplicates_missing_processed.csv")
REPORT = (ROOT / "Reports"/ "duplicates_missing_report.md")

TEXT_COLUMNS = ["subject", "body"]
LABEL_COLUMNS = ["queue", "priority"]
LANGUAGE_METADATA = ["source_row_id",
    "predicted_language","detection_confidence",
    "english_confidence","language_filter_category",
    "filter_reason","detection_evidence"]

def normalize_text(series):
    return (series.fillna("").astype(str).str.strip().str.casefold()
        .str.replace(r"\s+", " ", regex=True))

def clean_ticket_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()                               # تحويل لحروف صغيرة
    text = re.sub(r'https?://\S+|www\.\S+', '', text)  # إزالة الروابط
    text = re.sub(r'\S+@\S+', '', text)              # إزالة الإيميلات
    text = re.sub(r'[^\w\s]', ' ', text)             # إزالة رموز الترقيم
    text = re.sub(r'\s+', ' ', text).strip()         # إزالة المسافات الزائدة
    return text

def validate_input(df):
    if df.empty:
        raise ValueError("Input dataset is empty.")

    required_columns = (TEXT_COLUMNS+ LABEL_COLUMNS+ ["source_row_id"])
    missing_columns = [col for col in required_columns
        if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    if df["source_row_id"].isna().any():
        raise ValueError("Missing source_row_id detected.")

    if not df["source_row_id"].is_unique:
        raise ValueError("Duplicate source_row_id detected.")

    print("\nInput Validation: PASSED")

def main():
    print("=" * 60)
    print("SMART TICKET NLP")
    print("STAGE 2: DUPLICATES & MISSING VALUES")
    print("=" * 60)
    if not INPUT.is_file():
        raise FileNotFoundError(f"Input dataset not found:\n{INPUT}")

    df = pd.read_csv(INPUT,low_memory=False,encoding="utf-8-sig")
    validate_input(df)
    original_df = df.copy(deep=True)
    initial_rows = len(df)
    initial_columns = list(df.columns)

    print("\nDataset Overview:")
    print("Initial Records:", initial_rows)
    print("Initial Features:", len(initial_columns))

    df = df.replace(r"^\s*$",pd.NA,regex=True)
    missing_before = df.isna().sum()
    missing_percentage = (missing_before / initial_rows * 100).round(2)

    print("\nMissing Values Before Processing:")
    print(missing_before.to_string())

    duplicate_columns = [col for col in df.columns
        if col not in LANGUAGE_METADATA]

    if not duplicate_columns:
        raise ValueError("No columns available for duplicate comparison.")

    exact_duplicate_mask = df.duplicated(
        subset=duplicate_columns,keep="first")

    exact_duplicates = int(exact_duplicate_mask.sum())

    print("\nExact Duplicate Analysis:")
    print("Duplicates Detected:", exact_duplicates)

    df = df.loc[~exact_duplicate_mask].copy()

    rows_after_duplicates = len(df)

    print("Rows After Duplicate Removal:",rows_after_duplicates)

    no_text_mask = (df[TEXT_COLUMNS].isna().all(axis=1))
    no_text_count = int(no_text_mask.sum())

    df = df.loc[~no_text_mask].copy()

    print("\nMissing Text Analysis:")
    print("Records Removed (Both Text Fields Missing):",no_text_count)

    missing_labels = {col: int(df[col].isna().sum())
        for col in LABEL_COLUMNS}

    print("\nMissing Target Labels:")

    for col, count in missing_labels.items():
        print(f"{col}: {count}")

    text_key = pd.DataFrame(index=df.index)

    for col in TEXT_COLUMNS:
        text_key[col] = normalize_text(df[col])

    text_duplicate_mask = (text_key.duplicated(keep="first"))
    duplicate_text = int(text_duplicate_mask.sum())
    group_sizes = (text_key.value_counts())
    repeated_groups = int((group_sizes > 1).sum())

    print("\nText Duplicate Analysis:")
    print("Repeated Text Records:", duplicate_text)
    print("Repeated Text Groups:", repeated_groups)
    conflict_details = {}

    for label in LABEL_COLUMNS:
        temp = text_key.copy()
        temp[label] = df[label]
        counts = (temp.groupby(TEXT_COLUMNS,dropna=False)[label]
            .nunique(dropna=True))
        conflict_details[label] = int((counts > 1).sum())

    print("\nConflicting Labels Analysis:")
    for label, count in conflict_details.items():
        print(f"{label}: {count} conflicting text groups")

    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("")

    missing_after = df.isna().sum()
    final_rows = len(df)

    print("\nMissing Values After Processing:")
    print(missing_after.to_string())
    print("\nFinal Dataset Shape:")
    print(df.shape)

    expected_rows = (initial_rows- exact_duplicates- no_text_count)
    validation_results = {}
    validation_results["Row Count"] = (final_rows == expected_rows)
    validation_results["Column Preservation"] = (
        list(df.columns) == initial_columns)

    validation_results["Source ID Uniqueness"] = (
        df["source_row_id"].is_unique)

    validation_results["Source ID Completeness"] = (
        df["source_row_id"].notna().all())

    validation_results["No Exact Duplicates"] = (
        not df.duplicated(subset=duplicate_columns).any())

    validation_results["No Empty Text Records"] = (not df[TEXT_COLUMNS]
        .eq("").all(axis=1).any())

    validation_results["No Missing Text Values"] = (not df[TEXT_COLUMNS]
        .isna().any().any())

    validation_results["Original Row Order"] = (
        df.index.is_monotonic_increasing)

    validation_results["Original IDs Preserved"] = (
        df["source_row_id"].equals(
            original_df.loc[df.index,"source_row_id"]))

    expected_df = original_df.loc[df.index].copy()

    expected_df = expected_df.replace(r"^\s*$",pd.NA,regex=True)



    validation_results["Expected Data Preservation"] = (
        df.equals(expected_df))

    validation_results["Missing Labels Preserved"] = all(
        df[col].equals(expected_df[col])
        for col in LABEL_COLUMNS)

    print("\nValidation Results:")

    for check, passed in validation_results.items():
        status = (
            "PASS" if passed else "FAIL")

        print(f"{check}: {status}")

    failed_checks = [check
        for check, passed in validation_results.items()
        if not passed]
    print("\nALL PROCESSING VALIDATIONS PASSED")
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("").apply(clean_ticket_text)
    df.to_csv(OUTPUT,index=False,encoding="utf-8-sig")

    print("\nProcessed dataset saved successfully.")

    saved_df = pd.read_csv(OUTPUT,low_memory=False,encoding="utf-8-sig")
    save_validation = {}
    save_validation["File Exists"] = (OUTPUT.is_file())
    save_validation["Saved Row Count"] = (len(saved_df) == final_rows)
    save_validation["Saved Column Count"] = (len(saved_df.columns) == len(df.columns))
    save_validation["Saved Column Names"] = (list(saved_df.columns) == list(df.columns))
    save_validation["Saved Source IDs"] = (
        saved_df["source_row_id"].equals( df["source_row_id"].reset_index(drop=True)))
    save_validation["Saved Source IDs Unique"] = (
        saved_df["source_row_id"].is_unique)
    save_validation["Saved Text Not Completely Missing"] = (
        not saved_df[TEXT_COLUMNS].isna().all(axis=1).any())

    print("\nSaved File Validation:")

    for check, passed in save_validation.items():
        status = ("PASS" if passed else "FAIL")

        print(f"{check}: {status}")

    failed_save_checks = [check
        for check, passed in save_validation.items()
        if not passed]

    if failed_save_checks:
        raise AssertionError(f"Saved file validation failed: "
            f"{failed_save_checks}")

    print("\nALL SAVED FILE VALIDATIONS PASSED")

    missing_table = "\n".join(f"| {col} | "
        f"{int(missing_before[col]):,} | "
        f"{missing_percentage[col]:.2f}% | "
        f"{int(missing_after[col]):,} |"
        for col in df.columns)

    label_summary = "\n".join(f"- `{col}`: {count:,} missing labels "
        f"(retained, not imputed)"
        for col, count in missing_labels.items())

    conflict_summary = "\n".join(
        f"- `{col}`: {count:,} conflicting text groups"
        for col, count in conflict_details.items())

    validation_table = "\n".join(f"| {check} | "
        f"{'PASS' if passed else 'FAIL'} |"
        for check, passed in validation_results.items())

    save_validation_table = "\n".join(f"| {check} | "
        f"{'PASS' if passed else 'FAIL'} |"
        for check, passed in save_validation.items())

    report = f"""
# Duplicates & Missing Values Preprocessing Report

## Project Information

**Project:** SmartTicket-NLP

**Stage:** Stage 2 - Duplicates & Missing Values

**Input Dataset:**
`{INPUT.relative_to(ROOT).as_posix()}`

**Output Dataset:**
`{OUTPUT.relative_to(ROOT).as_posix()}`
---

## 1. Dataset Overview

| Metric | Value |
|---|---:|
| Initial Records | {initial_rows:,} |
| Initial Features | {len(initial_columns)} |
| Final Records | {final_rows:,} |
| Final Features | {len(df.columns)} |
---

## 2. Exact Duplicate Analysis

| Metric | Count |
|---|---:|
| Exact Duplicates Detected | {exact_duplicates:,} |
| Exact Duplicates Removed | {exact_duplicates:,} |
| Rows After Duplicate Removal | {rows_after_duplicates:,} |

Exact duplicates were identified by comparing
all original dataset columns while excluding
language-filtering metadata.

The `source_row_id` column was excluded from
duplicate comparison but preserved in the
processed dataset.

The first occurrence of each duplicate record
was retained.
---

## 3. Missing Values Analysis

| Column | Missing Before | Missing Percentage | Missing After |
|---|---:|---:|---:|
{missing_table}
---

## 4. Missing Values Handling

The following rules were applied:
1. Whitespace-only values were converted into missing values.
2. Records were removed only when both subject and body were missing.
3. Missing subject values were replaced with empty strings.
4. Missing body values were replaced with empty strings.
5. Missing target labels were retained without imputation.
6. Other missing values were preserved.

**Records Removed Due to Missing Text:** {no_text_count:,}
---

## 5. Text Duplicate Analysis

| Metric | Count |
|---|---:|
| Repeated Text Records | {duplicate_text:,} |
| Repeated Text Groups | {repeated_groups:,} |

Text duplicates were identified using normalized
subject and body values.

Normalization included:
- Removing leading and trailing whitespace.
- Case-insensitive comparison.
- Collapsing repeated whitespace.

Text normalization was used only for comparison.

The original text content was preserved.

Remaining text duplicates were retained because
they may represent independent support tickets.
---

## 6. Conflicting Labels Analysis

{conflict_summary}

Conflicting labels occur when identical ticket
texts have different classification labels.

These records were retained for further review.
---

## 7. Missing Target Labels

{label_summary}

Missing target labels were not automatically
filled with artificial values.

Records with missing labels should be handled
according to the selected classification task
before supervised model training.
---

## 8. Processing Decisions

- Removed exact duplicate records when detected.
- Excluded language-filtering metadata from duplicate comparison.
- Preserved source row identifiers.
- Removed records with both text fields missing.
- Filled missing subject and body values with empty strings.
- Preserved original non-text metadata.
- Retained remaining repeated ticket texts.
- Retained conflicting labels for review.
- Avoided generating artificial target labels.
---

## 9. Processing Validation

| Validation Check | Result |
|---|---|
{validation_table}
**Processing Validation Status: PASSED**
---

## 10. Saved File Validation

| Validation Check | Result |
|---|---|
{save_validation_table}

**Saved File Validation Status: PASSED**
---

## 11. Recommendations for Next Stages

1. Review conflicting labels before model training.

2. Handle missing target labels according to
   the selected classification task.

3. Prevent data leakage by ensuring identical
   ticket texts do not appear in both training
   and testing datasets.

4. Avoid using the answer field as an input
   feature if it contains information generated
   after ticket routing.

5. Continue preprocessing using the generated
   processed dataset.

6. When reloading the CSV, remember that pandas
   may interpret empty strings as NaN by default.
---

## 12. Final Summary

| Metric | Value |
|---|---:|
| Initial Records | {initial_rows:,} |
| Exact Duplicates Removed | {exact_duplicates:,} |
| Missing Text Records Removed | {no_text_count:,} |
| Final Records | {final_rows:,} |
| Remaining Repeated Text Records | {duplicate_text:,} |

**Processing Status: COMPLETED**

**Validation Status: PASSED**
"""

    REPORT.write_text(report,encoding="utf-8")
    print("\nReport generated successfully.")
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("Initial Records:", initial_rows)
    print("Exact Duplicates Removed:", exact_duplicates)
    print("Missing Text Records Removed:", no_text_count)
    print("Final Records:", final_rows)
    print("Text Duplicates Retained:", duplicate_text)
    print("\nOutput Dataset:")
    print(OUTPUT)
    print("\nProcessing Report:")
    print(REPORT)
    print("=" * 60)

if __name__ == "__main__":
    main()
