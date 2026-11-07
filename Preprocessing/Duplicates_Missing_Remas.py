"""
SmartTicket-NLP
Stage 2: Duplicates & Missing Values Preprocessing

Input:
Data/Processed/sara/english_candidates.csv

Outputs:
1. Data/Processed/duplicates_missing/duplicates_missing_processed.csv
2. Reports/duplicates_missing_report.md

Required Library:
pandas
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT = (ROOT/ "Data" / "Processed"/ "sara"/ "english_candidates.csv")

OUTPUT = (ROOT/ "Data"/ "Processed" / "duplicates_missing"
    / "duplicates_missing_processed.csv")

REPORT = (ROOT/ "Reports"/ "duplicates_missing_report.md")

TEXT_COLUMNS = ("subject", "body")
LABEL_COLUMNS = ("queue", "priority")

def main():
    print("=" * 60)
    print("SMART TICKET NLP")
    print("DUPLICATES & MISSING VALUES PREPROCESSING")
    print("=" * 60)

    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Input file not found: {INPUT}\n"
            "Make sure Sara's dataset exists."
        )

    df = pd.read_csv(INPUT, low_memory=False)

    if df.empty:
        raise ValueError("Input dataset is empty.")

    missing_columns = [
        col for col in TEXT_COLUMNS
        if col not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    initial_rows = len(df)
    print("\nDataset loaded successfully.")
    print("Initial rows:", initial_rows)
    print("Initial columns:", len(df.columns))

    df = df.replace( r"^\s*$", pd.NA,regex=True)

    missing_before = df.isna().sum()
    missing_percentage = (missing_before / initial_rows * 100).round(2)

    print("\nMissing Values Before Processing:")
    print(missing_before)

    print("\nMissing Values Percentage:")
    print(missing_percentage)

    exact_duplicates = int( df.duplicated().sum() )

    print("\nExact duplicate rows:", exact_duplicates)

    df = df.drop_duplicates().copy()
    rows_after_duplicates = len(df)

    print("Rows after exact duplicate removal:",
        rows_after_duplicates
    )

    no_text_mask = df[list(TEXT_COLUMNS)].isna().all(axis=1)

    no_text_count = int(no_text_mask.sum())

    df = df.loc[~no_text_mask].copy()

    print("\nRows removed due to missing subject and body:",
        no_text_count
    )

    available_labels = [
        col for col in LABEL_COLUMNS
        if col in df.columns
    ]

    missing_labels = {}
    for col in available_labels:

        missing_labels[col] = int(df[col].isna().sum())

    print("\nMissing Target Labels:")

    for col, count in missing_labels.items():
        print(f"{col}: {count}")

    key = pd.DataFrame(index=df.index)
    for col in TEXT_COLUMNS:
        key[col] = (df[col].fillna("").astype(str).str.strip().str.casefold()
            .str.replace(r"\s+"," ",regex=True)
        )

    duplicate_text = int(key.duplicated(keep="first").sum())

    repeated_groups = int((key.value_counts() > 1).sum())

    print("\nText Duplicate Analysis:")
    print("Repeated text records:",duplicate_text)
    print("Repeated text groups:",repeated_groups)

    conflict_details = {}
    for label in available_labels:
        temp = key.copy()
        temp[label] = df[label]
        counts = (
            temp.groupby(list(TEXT_COLUMNS),dropna=False)[label].nunique(dropna=True))
        conflict_details[label] = int((counts > 1).sum())

    print("\nConflicting Labels Analysis:")

    for label, count in conflict_details.items():
        print(f"{label}: {count} conflicting text groups")

    for col in TEXT_COLUMNS:df[col] = df[col].fillna("")

    missing_after = df.isna().sum()
    final_rows = len(df)

    print("\nMissing Values After Processing:")
    print(missing_after)

    print("\nFinal Dataset Shape:")
    print(df.shape)

    expected_rows = (initial_rows- exact_duplicates- no_text_count)

    if final_rows != expected_rows:
        raise AssertionError("Unexpected row count after processing.")

    if df[list(TEXT_COLUMNS)].eq("").all(axis=1).any():
        raise AssertionError("Records with no usable text remain.")

    if df.duplicated().any():
        raise AssertionError("Exact duplicate rows still exist.")
    print("\nData Validation: PASSED")

    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.parent.mkdir(parents=True,exist_ok=True)

    df.to_csv(OUTPUT,index=False,encoding="utf-8-sig")
    print("\nProcessed dataset saved successfully.")

    missing_table = "\n".join(f"| {col} | "
        f"{int(missing_before[col]):,} | "
        f"{missing_percentage[col]:.2f}% | "
        f"{int(missing_after[col]):,} |"
        for col in df.columns)

    label_summary = "\n".join(
        f"- `{col}`: {count:,} missing labels "
        f"(retained, not imputed)"
        for col, count in missing_labels.items()
        )or "- No expected target columns found."

    conflict_summary = "\n".join(
        f"- `{col}`: {count:,} conflicting text groups"
        for col, count in conflict_details.items()
    ) or "- No expected label columns found."

    report = f"""
# Duplicates & Missing Values Processing Report

## Project Information

Project: SmartTicket-NLP

Stage: Duplicates & Missing Values Preprocessing

Input Dataset:
`{INPUT.relative_to(ROOT).as_posix()}`
Output Dataset:
`{OUTPUT.relative_to(ROOT).as_posix()}`
---
## 1. Dataset Overview

- Initial Records: {initial_rows:,}
- Initial Features: {len(df.columns)}
- Final Records: {final_rows:,}
- Final Features: {len(df.columns)}
---

## 2. Exact Duplicate Analysis

- Exact Duplicate Rows Detected: {exact_duplicates:,}
- Exact Duplicate Rows Removed: {exact_duplicates:,}
- Rows After Duplicate Removal: {rows_after_duplicates:,}
Fully identical records were removed to reduce
unnecessary data redundancy.
---

## 3. Missing Values Analysis

| Column | Missing Before | Missing Percentage | Missing After |
|---|---:|---:|---:|
{missing_table}
---

## 4. Missing Values Handling

The following processing rules were applied:

1. Whitespace-only values were converted into missing values.

2. Records were removed only when both subject
   and body were missing.

3. Missing subject values were replaced with
   empty strings.

4. Missing body values were replaced with
   empty strings.

5. Missing target labels were preserved without
   assigning artificial values.

6. Other missing values were retained.

Records Removed Due to Missing Text:
{no_text_count:,}
---

## 5. Text Duplicate Analysis

Repeated Text Records:
{duplicate_text:,}

Repeated Text Groups:
{repeated_groups:,}

Text duplicates were detected using normalized
subject and body values.

Normalization included:

- Removing leading and trailing whitespace.
- Case-insensitive comparison.
- Collapsing repeated whitespace.

Original text values were preserved.

Text duplicates were retained because they may
represent legitimate independent support tickets.
---

## 6. Conflicting Labels Analysis

{conflict_summary}

Conflicting labels occur when identical ticket
texts have different classification labels.

These records were retained for further review.
---

## 7. Missing Target Labels

{label_summary}

Missing labels were not automatically filled.

Before supervised model training, records
without the required target label must be handled
according to the selected classification task.
---

## 8. Processing Decisions

- Removed fully identical rows.
- Removed records without usable subject or body.
- Preserved original text content.
- Preserved non-text metadata.
- Retained repeated ticket texts.
- Retained conflicting labels for review.
- Avoided generating artificial target labels.
---

## 9. Recommendations for Next Stages

1. Review conflicting labels before model training.

2. Handle missing target labels separately for
   ticket routing and priority classification.

3. Prevent data leakage by ensuring identical
   ticket texts do not appear in both training
   and testing datasets.

4. Avoid using the answer field as an input feature
   if it contains information generated after
   ticket routing.

5. Continue with the next preprocessing stage
   using the generated processed dataset.

6. When reloading the CSV, note that pandas may
   interpret empty strings as NaN by default.
---

## 10. Final Validation

- Row Count Validation: PASSED
- Missing Text Validation: PASSED
- Exact Duplicate Validation: PASSED

Final Dataset Records: {final_rows:,}

Processing Status: COMPLETED
"""

    REPORT.write_text(report,encoding="utf-8")
    print("\nReport generated successfully.")
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("Initial Rows:", initial_rows)
    print("Exact Duplicates Removed:",exact_duplicates)
    print("Rows Removed Due to Missing Text:",no_text_count)
    print("Final Rows:", final_rows)
    print("Text Duplicates Retained:",duplicate_text)
    print("\nOutput Dataset:")
    print(OUTPUT)
    print("\nProcessing Report:")
    print(REPORT)
    print("=" * 60)

if __name__ == "__main__":
    main()