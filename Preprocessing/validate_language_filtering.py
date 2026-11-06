from pathlib import Path
import argparse
import importlib.util

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "Data"
OUTPUT = ROOT / "Data" / "Processed" / "sara" / "english_candidates.csv"
REPORT_DIR = ROOT / "Reports" / "sara"
SAMPLE = REPORT_DIR / "language_validation_sample.csv"
REPORT = REPORT_DIR / "language_validation_results.md"

SAMPLE_SIZE = 100
SEED = 42


def find_raw():
    names = [
        "rowdata.csv",
        "rawdata.csv",
        "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
    ]
    for folder in [RAW_DIR, RAW_DIR / "raw", RAW_DIR / "Raw", ROOT]:
        for name in names:
            path = folder / name
            if path.exists():
                return path
    raise FileNotFoundError("Raw dataset not found.")


def load_filter():
    folder = ROOT / "Preprocessing"
    scripts = [
        folder / "language_filtering_sara.py",
        folder / "language_filtering_sara_final.py",
        folder / "language_filtering_sara (2).py",
    ]
    path = next((p for p in scripts if p.exists()), None)
    if path is None:
        raise FileNotFoundError("Sara's Python file was not found.")

    spec = importlib.util.spec_from_file_location("sara_filter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(find_raw())
    english = pd.read_csv(OUTPUT)

    print("=== DATA INTEGRITY VALIDATION ===")

    required = [
        "source_row_id",
        "language_filter_category",
        "predicted_language",
    ]

    assert all(c in english.columns for c in required)
    assert english["source_row_id"].notna().all()
    assert english["source_row_id"].is_unique
    assert english["source_row_id"].between(0, len(raw) - 1).all()
    assert english["language_filter_category"].eq(
        "ENGLISH_CANDIDATE"
    ).all()

    ids = english["source_row_id"].astype(int)
    original = raw.iloc[ids.to_numpy()].reset_index(drop=True)
    exported = english.reset_index(drop=True)

    for column in raw.columns:
        assert column in english.columns
        assert original[column].equals(exported[column]), (
            f"Original values changed: {column}"
        )

    print("Data integrity: PASS")
    print("Raw rows:", len(raw))
    print("Accepted rows:", len(english))
    print("Excluded rows:", len(raw) - len(english))

    sara = load_filter()
    predictions = []

    for i, row in raw.iterrows():
        subject = row["subject"] if "subject" in raw.columns else None
        result = sara.classify((i, subject, row["body"]))
        predictions.append(result[4] == "ENGLISH_CANDIDATE")

        if (i + 1) % 5000 == 0:
            print("Checked:", i + 1)

    raw["predicted_english"] = predictions
    raw["source_row_id"] = range(len(raw))

    accepted_ids = set(ids.tolist())
    recalculated_ids = set(
        raw.loc[raw["predicted_english"], "source_row_id"]
    )

    assert accepted_ids == recalculated_ids, (
        "Output does not match the current Sara code. "
        "Run Sara's filtering script again first."
    )

    print("Code/output consistency: PASS")

    accepted = raw[raw["predicted_english"]]
    rejected = raw[~raw["predicted_english"]]

    if len(accepted) < SAMPLE_SIZE or len(rejected) < SAMPLE_SIZE:
        raise ValueError("Not enough records for sampling.")

    sample = pd.concat([
        accepted.sample(SAMPLE_SIZE, random_state=SEED),
        rejected.sample(SAMPLE_SIZE, random_state=SEED)
    ])

    sample = sample.sample(frac=1, random_state=SEED)
    sample = sample.reset_index(drop=True)

    columns = [
        "source_row_id", "subject", "body",
        "predicted_english"
    ]
    if "language" in sample.columns:
        columns.append("language")

    sample = sample[columns].copy()
    sample["manual_label"] = ""

    sample.to_csv(SAMPLE, index=False, encoding="utf-8-sig")

    print("\nValidation sample created:")
    print(SAMPLE)
    print("Review the manual_label column before running score.")


def score():
    df = pd.read_csv(SAMPLE, dtype={"manual_label": "string"})

    labels = df["manual_label"].fillna("").str.strip()

    if not labels.isin(["0", "1", "?"]).all():
        raise ValueError(
            "Fill every manual_label with 1, 0, or ?."
        )

    uncertain = int((labels == "?").sum())
    valid = df[labels.isin(["0", "1"])].copy()
    valid["actual"] = labels[labels.isin(["0", "1"])].astype(int)

    pred = valid["predicted_english"]
    if pred.dtype != bool:
        pred = pred.astype(str).str.lower().eq("true")

    actual = valid["actual"].eq(1)

    tp = int((pred & actual).sum())
    fp = int((pred & ~actual).sum())
    fn = int((~pred & actual).sum())
    tn = int((~pred & ~actual).sum())

    def divide(a, b):
        return a / b if b else 0.0

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * precision * recall, precision + recall)
    accuracy = divide(tp + tn, len(valid))

    raw_count = len(pd.read_csv(find_raw()))
    accepted_count = len(pd.read_csv(OUTPUT))
    rejected_count = raw_count - accepted_count

    accepted_reviewed = tp + fp
    rejected_reviewed = tn + fn

    if accepted_reviewed == 0 or rejected_reviewed == 0:
        raise ValueError("Both groups need reviewed records.")

    estimated_tp = accepted_count * divide(tp, accepted_reviewed)
    estimated_fp = accepted_count * divide(fp, accepted_reviewed)
    estimated_fn = rejected_count * divide(fn, rejected_reviewed)
    estimated_tn = rejected_count * divide(tn, rejected_reviewed)

    wp = divide(estimated_tp, estimated_tp + estimated_fp)
    wr = divide(estimated_tp, estimated_tp + estimated_fn)
    wf1 = divide(2 * wp * wr, wp + wr)
    wa = divide(estimated_tp + estimated_tn, raw_count)

    report = f"""# Language Filtering Validation Report

## Method
- Stratified random sample: {SAMPLE_SIZE} accepted and {SAMPLE_SIZE} excluded
- Random seed: {SEED}
- Ground truth: manually reviewed body text
- Uncertain records excluded from metric calculation

## Sample Results

| Metric | Value |
|---|---:|
| Accuracy | {accuracy:.2%} |
| Precision | {precision:.2%} |
| Recall | {recall:.2%} |
| F1-score | {f1:.2%} |

## Confusion Matrix

| | Actual English | Actual Non-English |
|---|---:|---:|
| Predicted English | {tp} | {fp} |
| Predicted Non-English | {fn} | {tn} |

## Estimated Dataset-Level Metrics

| Metric | Estimate |
|---|---:|
| Accuracy | {wa:.2%} |
| Precision | {wp:.2%} |
| Recall | {wr:.2%} |
| F1-score | {wf1:.2%} |

## Review Summary
- Reviewed records: {len(valid)}
- Uncertain records: {uncertain}
- Total sampled: {len(df)}

## Limitations
- Estimates are based on a sample, not all records.
- The sample is stratified, so unweighted sample metrics
  do not represent the original class proportions.
- Weighted estimates account for accepted/excluded group sizes.
- Uncertain labels are excluded and may bias estimates.
- No confidence intervals are calculated.
- The original language column is not treated as ground truth.
"""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")

    print("\n=== VALIDATION RESULTS ===")
    print("Estimated accuracy:", f"{wa:.2%}")
    print("Estimated precision:", f"{wp:.2%}")
    print("Estimated recall:", f"{wr:.2%}")
    print("Estimated F1:", f"{wf1:.2%}")
    print("Uncertain:", uncertain)
    print("Report:", REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "score"])
    args = parser.parse_args()

    if args.mode == "prepare":
        prepare()
    else:
        score()
