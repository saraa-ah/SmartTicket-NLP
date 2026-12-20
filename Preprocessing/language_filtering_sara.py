"""English language filtering and data inspection for the ticket dataset.

Outputs ONLY:
  Data/Processed/english_candidates.csv
  Reports/language_filtering_report.md

Requires: pip install pandas lingua-language-detector
Run from any working directory: python Preprocessing/language_filtering_sara.py
"""
from pathlib import Path
from collections import Counter
import hashlib
import re
import time

import pandas as pd
from lingua import Language, LanguageDetectorBuilder

RAW_DATASET_NAMES = (
    "rowdata.csv", "rawdata.csv",
    "aa_dataset-tickets-multi-lang-5-2-50-version.csv",
)
# These are pragmatic starting values, NOT validated on your dataset.
STRONG_ENGLISH_SCORE = 0.70
ENGLISH_MARGIN = 0.15
SHORT_ENGLISH_SCORE = 0.85
SHORT_ENGLISH_MARGIN = 0.25
MIN_SHORT_WORDS = 2
MIN_SHORT_LETTERS = 8
MIN_NONLATIN_LETTERS = 3
DETECTOR = LanguageDetectorBuilder.from_all_spoken_languages().build()
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


def project_root():
    script = Path(__file__).resolve()
    if script.parent.name != "Preprocessing":
        raise RuntimeError("Put this Python file inside the repository's Preprocessing folder.")
    root = script.parent.parent
    if not (root / "Data").is_dir():
        raise FileNotFoundError(f"Missing Data folder: {root / 'Data'}")
    return root


def find_dataset(root):
    for folder in (root / "Data", root / "Data" / "raw", root / "Data" / "Raw", root):
        for name in RAW_DATASET_NAMES:
            path = folder / name
            if path.is_file():
                return path
    raise FileNotFoundError(f"Dataset not found; checked: {', '.join(RAW_DATASET_NAMES)}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_for_detection(value):
    """Clean whitespace for detection ONLY; original CSV values are untouched."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def scores(text):
    if not text:
        return "unknown", 0.0, 0.0, 0.0
    ranked = DETECTOR.compute_language_confidence_values(text)
    if not ranked:
        return "unknown", 0.0, 0.0, 0.0
    top = ranked[0]
    second = float(ranked[1].value) if len(ranked) > 1 else 0.0
    english = next((float(x.value) for x in ranked if x.language == Language.ENGLISH), 0.0)
    return top.language.iso_code_639_1.name.lower(), float(top.value), second, english


def significant_nonlatin(text):
    """Reject clearly non-Latin writing; accents in Latin scripts are allowed."""
    return sum(1 for c in text if c.isalpha() and not (
        'A' <= c <= 'Z' or 'a' <= c <= 'z' or
        '\u00c0' <= c <= '\u024f'  # Latin extended
    )) >= MIN_NONLATIN_LETTERS


def classify(row):
    row_id, subject_value, body_value = row
    body = normalize_for_detection(body_value)
    subject = normalize_for_detection(subject_value)
    if not body:
        return row_id, "unknown", 0.0, 0.0, "EXCLUDED_UNCERTAIN", "empty_body", "body"

    # Body remains primary evidence. Subject helps with short or borderline bodies.
    body_lang, body_top, body_second, body_en = scores(body)
    body_margin = body_top - body_second
    words = len(WORD_RE.findall(body))
    letters = sum(c.isalpha() for c in body)
    short = words < 4 or letters < 25
    subject_lang, subject_top, _, subject_en = scores(subject)
    subject_supports_en = subject_lang == "en" and subject_top >= 0.70

    # If customer text uses a substantial non-Latin script, do not promote it
    # to English merely because the subject is English.
    if significant_nonlatin(body):
        return row_id, body_lang, body_top, body_en, "EXCLUDED_NON_ENGLISH", "non_latin_body", "body"

    if body_lang == "en":
        if not short and body_top >= STRONG_ENGLISH_SCORE and body_margin >= ENGLISH_MARGIN:
            return row_id, body_lang, body_top, body_en, "ENGLISH_CANDIDATE", "confident_body", "body"
        if short and words >= MIN_SHORT_WORDS and letters >= MIN_SHORT_LETTERS and body_top >= SHORT_ENGLISH_SCORE and body_margin >= SHORT_ENGLISH_MARGIN:
            return row_id, body_lang, body_top, body_en, "ENGLISH_CANDIDATE", "confident_short_body", "body"
        if subject_supports_en and body_top >= 0.55 and body_margin >= 0.05:
            return row_id, body_lang, body_top, body_en, "ENGLISH_CANDIDATE", "subject_supports_body", "body+subject"
        return row_id, body_lang, body_top, body_en, "EXCLUDED_UNCERTAIN", "weak_english_evidence", "body"

    # When the body is ambiguous, independently evaluate the subject + body.
    # Do not override a confident non-English body with an English subject.
    if body_top >= 0.70 and body_margin >= 0.15:
        return row_id, body_lang, body_top, body_en, "EXCLUDED_NON_ENGLISH", "confident_other_language", "body"
    if subject_supports_en and words >= MIN_SHORT_WORDS and letters >= MIN_SHORT_LETTERS:
        combined_lang, combined_top, combined_second, _ = scores(subject + ". " + body)
        if combined_lang == "en" and combined_top >= 0.75 and combined_top - combined_second >= 0.20 and body_en >= 0.25:
            return row_id, body_lang, body_top, body_en, "ENGLISH_CANDIDATE", "supported_by_combined_text", "body+subject"
    return row_id, body_lang, body_top, body_en, "EXCLUDED_UNCERTAIN", "ambiguous_language", "body"


def markdown_table(rows, headings):
    def cell(x):
        return str(x).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(cell, headings)) + " |",
             "| " + " | ".join(["---"] * len(headings)) + " |"]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    return "\n".join(lines)


def main():
    start = time.time()
    root = project_root()
    source = find_dataset(root)
    original_hash = sha256(source)
    raw = pd.read_csv(source)
    required = {"body", "queue", "priority"}
    if raw.empty:
        raise ValueError("The dataset is empty.")
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(raw.columns))}")
    if "source_row_id" in raw.columns:
        raise ValueError("Raw data already contains source_row_id.")
    print(f"Reading {len(raw):,} records from {source.name}...", flush=True)

    records = ((i, raw["subject"].iloc[i] if "subject" in raw else None,
                raw["body"].iloc[i]) for i in range(len(raw)))
    results = []
    for i, record in enumerate(records, 1):
        results.append(classify(record))
        if i % 5000 == 0 or i == len(raw):
            print(f"Language checked: {i:,}/{len(raw):,}", flush=True)

    metadata_columns = ["source_row_id", "predicted_language", "detection_confidence",
                        "english_confidence", "language_filter_category", "filter_reason", "detection_evidence"]
    meta = pd.DataFrame(results, columns=metadata_columns)
    combined = pd.concat([raw.reset_index(drop=True), meta], axis=1)
    english = combined.loc[combined["language_filter_category"].eq("ENGLISH_CANDIDATE")].copy()
    counts = combined["language_filter_category"].value_counts()
    reasons = combined["filter_reason"].value_counts()

    tests = {
        "Every input row classified once": len(combined) == len(raw) and meta["source_row_id"].is_unique,
        "Category totals match input": int(counts.sum()) == len(raw),
        "English export contains English candidates only": english["language_filter_category"].eq("ENGLISH_CANDIDATE").all(),
        "All original values preserved": all(combined[c].equals(raw[c].reset_index(drop=True)) for c in raw.columns),
        "Confidence scores within [0, 1]": combined["detection_confidence"].between(0, 1).all(),
        "Original raw file unchanged": sha256(source) == original_hash,
    }
    if not all(tests.values()):
        raise RuntimeError(f"Validation failed: {[k for k, ok in tests.items() if not ok]}")

    output_dir = root / "Rerun_Results" / "Data" / "Processed"
    report_dir = root / "Rerun_Results" / "Reports" / "Preprocessing"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "english_candidates_Sara.csv"
    report_path = report_dir / "language_filtering_report.md"
    if output_path.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing rerun output: {output_path}")
    english.to_csv(output_path, index=False, encoding="utf-8-sig")

    missing = raw.isna().sum()
    body_blank = int(raw["body"].map(lambda x: not normalize_for_detection(x)).sum())
    word_counts = raw["body"].map(lambda x: len(WORD_RE.findall(normalize_for_detection(x))))
    subject_body_cols = [c for c in ("subject", "body") if c in raw.columns]
    report = [
        "# Language Filtering and Data Inspection — Handoff Report", "",
        "## Purpose", "",
        "Detect likely English customer-written ticket bodies and preserve original columns. "
        "Only English candidates proceed to the next preprocessing step. "
        "Excluded rows are counted but not exported to extra CSV files.", "",
        "## Source integrity", "",
        f"- Source: `{source.relative_to(root).as_posix()}`",
        f"- Total rows: {len(raw):,}",
        f"- Original columns: {', '.join(map(str, raw.columns))}",
        f"- SHA-256: `{original_hash}`",
        "- Raw file unchanged: YES", "",
        "## Data inspection", "",
        f"- Blank/whitespace-only body values: {body_blank:,}",
        f"- Fully duplicate rows beyond first: {int(raw.duplicated().sum()):,}",
        f"- Duplicate body values (excluding missing) beyond first: {int(raw['body'].dropna().duplicated().sum()):,}",
        f"- Duplicate subject/body pairs beyond first: {int(raw[subject_body_cols].duplicated().sum()):,}",
        f"- Median body word count: {word_counts.median():.1f}",
        f"- Body word count range: {int(word_counts.min())}–{int(word_counts.max())}", "",
        "### Missing values", "",
        markdown_table([(c, int(missing[c]), f"{100 * missing[c] / len(raw):.2f}%") for c in raw.columns],
                       ["Column", "Missing", "Percent"]), "",
        "### Queue distribution (original vs English candidates)", "",
        markdown_table([(str(k), int(v), int(english['queue'].value_counts(dropna=False).get(k, 0)))
                        for k, v in raw['queue'].value_counts(dropna=False).items()],
                       ["Queue", "Raw", "English"]), "",
        "### Priority distribution (original vs English candidates)", "",
        markdown_table([(str(k), int(v), int(english['priority'].value_counts(dropna=False).get(k, 0)))
                        for k, v in raw['priority'].value_counts(dropna=False).items()],
                       ["Priority", "Raw", "English"]), "",
        "## Language filtering results", "",
        markdown_table([(name, int(counts.get(name, 0)), f"{100 * counts.get(name, 0) / len(raw):.2f}%")
                        for name in ("ENGLISH_CANDIDATE", "EXCLUDED_NON_ENGLISH", "EXCLUDED_UNCERTAIN")],
                       ["Category", "Rows", "Percent"]), "",
        "### Decision reasons", "",
        markdown_table([(reason, int(count)) for reason, count in reasons.items()], ["Reason", "Rows"]), "",
        "### Detected languages (all source rows)", "",
        markdown_table([(lang, int(count)) for lang, count in combined['predicted_language'].value_counts().items()],
                       ["Language", "Rows"]), "",
        "## Method and limitations", "",
        "- Primary evidence is the customer-written `body`; `subject` is used only to support borderline cases.",
        "- Short English bodies are not automatically excluded: sufficiently strong evidence can retain them.",
        "- Confident non-English bodies and substantial non-Latin text are excluded.",
        "- Ambiguous records are excluded from the English-only pipeline; no manual review is performed.",
        "- Lingua scores are relative confidence values, not calibrated probabilities.",
        "- Thresholds are heuristics, not validated accuracy metrics. Sample-based language accuracy evaluation is recommended before model training.",
        "- No missing values or duplicates are removed, and no original column is modified.",
        "- `queue` and `priority` are future target labels, not language-detection features. Do not use `answer` as customer complaint text.", "",
        "## Files and handoff", "",
        f"- Next input: `Data/Processed/english_candidates.csv` ({len(english):,} rows).",
        "- Only this CSV and the present Markdown report are generated.",
        "- Keep `source_row_id` to trace records back to the original dataset.",
        "- Next team member should inspect and handle missing values/duplicates in their own preprocessing stage.", "",
        "## Validation", "",
        markdown_table([(name, "PASS" if passed else "FAIL") for name, passed in tests.items()],
                       ["Check", "Result"]), "",
        f"**Overall validation: {'PASS' if all(tests.values()) else 'FAIL'}**", "",
        f"Execution time: {time.time() - start:.1f} seconds.",
    ]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"English candidates: {len(english):,} -> {output_path}")
    print(f"Excluded non-English: {int(counts.get('EXCLUDED_NON_ENGLISH', 0)):,}")
    print(f"Excluded uncertain: {int(counts.get('EXCLUDED_UNCERTAIN', 0)):,}")
    print(f"Report: {report_path}\nValidation: PASS")


if __name__ == "__main__":
    main()
