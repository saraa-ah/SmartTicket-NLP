"""
Apply the approved manual exclusion of source_row_id 9697 from Test only.

This is a documented manual exception. It does not change the train dataset,
the grouping thresholds, or the automatic duplicate-detection logic.
"""

from pathlib import Path
import hashlib
import pandas as pd


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "Rerun_Results" / "Data" / "Processed"

SOURCE = DATA / "test_Hadeel_english_corrected.csv"
OUTPUT = DATA / "test_Hadeel_model_ready.csv"

REPORT = (
    ROOT
    / "Rerun_Results"
    / "Reports"
    / "Preprocessing"
    / "Manual_Test_Exclusion_9697.md"
)

ID_COLUMN = "source_row_id"
TICKET_ID = "9697"


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def sha256(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


# --------------------------------------------------
# 3. MAIN PROCESS
# --------------------------------------------------

def main() -> None:

    print("=" * 70)
    print("MANUAL TEST TICKET EXCLUSION")
    print("=" * 70)

    # Check input
    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"Required corrected Test file was not found:\n{SOURCE}"
        )

    # Protect existing outputs
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists. It will NOT be overwritten:\n{OUTPUT}"
        )

    if REPORT.exists():
        raise FileExistsError(
            f"Report already exists. It will NOT be overwritten:\n{REPORT}"
        )

    # Load corrected Test dataset
    df = pd.read_csv(
        SOURCE,
        dtype={ID_COLUMN: str},
        low_memory=False,
        encoding="utf-8-sig",
    )

    if ID_COLUMN not in df.columns:
        raise KeyError(
            f"Required identifier column '{ID_COLUMN}' is missing."
        )

    original_rows = len(df)

    print(f"Input rows: {original_rows}")
    print(f"Target ticket: {TICKET_ID}")

    # Find the approved ticket
    matches = df[ID_COLUMN].astype(str).str.strip() == TICKET_ID
    match_count = int(matches.sum())

    if match_count != 1:
        raise ValueError(
            f"Expected exactly one Test record with {ID_COLUMN}={TICKET_ID}, "
            f"but found {match_count}. No output was created."
        )

    # Exclude only the approved record from Test
    result = df.loc[~matches].copy()

    if len(result) != original_rows - 1:
        raise AssertionError(
            "Unexpected row-count change after exclusion."
        )

    if (
        result[ID_COLUMN].astype(str).str.strip() == TICKET_ID
    ).any():
        raise AssertionError(
            "The target ticket is still present in the output."
        )

    if result[ID_COLUMN].duplicated().any():
        raise AssertionError(
            "Duplicate source_row_id values were found in the output."
        )

    # Save output
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
    )

    # Re-read and validate saved output
    saved = pd.read_csv(
        OUTPUT,
        dtype={ID_COLUMN: str},
        low_memory=False,
        encoding="utf-8-sig",
    )

    if len(saved) != original_rows - 1:
        raise AssertionError(
            "Saved output row count does not match the expected count."
        )

    if (
        saved[ID_COLUMN].astype(str).str.strip() == TICKET_ID
    ).any():
        raise AssertionError(
            "Saved output still contains the excluded ticket."
        )

    if saved[ID_COLUMN].duplicated().any():
        raise AssertionError(
            "Saved output contains duplicate source_row_id values."
        )

    # --------------------------------------------------
    # 4. GENERATE AUDIT REPORT
    # --------------------------------------------------

    report_text = f"""# Manual Test Exclusion — source_row_id {TICKET_ID}

## Purpose

This step applies the approved manual exclusion of one reviewed ticket
from the held-out Test dataset.

This is an explicit manual exception. It is not an automatic duplicate
removal rule, does not change the frozen grouping thresholds, and does
not modify the Training dataset.

## Execution details

- Input file: `{SOURCE.relative_to(ROOT).as_posix()}`
- Output file: `{OUTPUT.relative_to(ROOT).as_posix()}`
- Identifier column: `{ID_COLUMN}`
- Excluded identifier: `{TICKET_ID}`
- Records found before exclusion: {original_rows}
- Matching records found: {match_count}
- Records excluded: 1
- Records remaining: {len(saved)}

## Validation

- Exactly one matching record was found.
- Exactly one record was removed from Test.
- The excluded identifier is absent from the saved output.
- The output contains unique `{ID_COLUMN}` values.
- The saved output was reloaded and validated successfully.
- The Training dataset was not modified by this script.

## Rationale

The exclusion is an approved manual risk-control decision following
review of a known similar-ticket pair. The pair did not meet the frozen
Stage 4 direct-link thresholds. Therefore, this action is documented
as a manual exception rather than an automatic grouping or threshold change.

## File integrity

- Input SHA-256: `{sha256(SOURCE)}`
- Output SHA-256: `{sha256(OUTPUT)}`

"""

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report_text, encoding="utf-8")

    # --------------------------------------------------
    # 5. FINAL SUMMARY
    # --------------------------------------------------

    print("\nEXCLUSION COMPLETED SUCCESSFULLY")
    print("-" * 70)
    print(f"Original Test rows : {original_rows}")
    print(f"Excluded records   : 1")
    print(f"Final Test rows    : {len(saved)}")
    print(f"Excluded ticket    : {TICKET_ID}")
    print(f"Output             : {OUTPUT.relative_to(ROOT)}")
    print(f"Report             : {REPORT.relative_to(ROOT)}")
    print("=" * 70)


if __name__ == "__main__":
    main()