from pathlib import Path
from multiprocessing import Pool, cpu_count, freeze_support
from collections import Counter
import hashlib
import re
import time
import pandas as pd
# pyrefly: ignore[missing-import]
from lingua import LanguageDetectorBuilder

DATASET_NAME = "rowdata.csv"
RAW_DATASET_NAMES = (
    "rowdata.csv",
    "rawdata.csv",
    "aa_dataset-tickets-multi-lang-5-2-50-version.csv",
)
CONFIDENCE_THRESHOLD = 0.70
MARGIN_THRESHOLD = 0.25
MIN_CHAR_LENGTH = 25
MIN_WORD_COUNT = 4
SUBJECT_MIN_WORDS = 3
SUBJECT_CONFIDENCE_THRESHOLD = 0.70
SENTENCE_CONFIDENCE_THRESHOLD = 0.75
_detector = None


def get_root():
    script = Path(__file__).resolve()
    root = script.parent.parent
    if script.parent.name != "Preprocessing":
        raise RuntimeError("Place this script inside the Preprocessing folder at the repository root.")
    if not (root / "Data").is_dir():
        raise FileNotFoundError(f"Expected Data folder at: {root / 'Data'}")
    return root


def find_dataset(root):
    seen = set()
    matches = []
    search_dirs = [
        root / "Data",
        root / "Data" / "raw",
        root / "Data" / "Raw",
        root,
    ]
    for directory in search_dirs:
        for name in RAW_DATASET_NAMES:
            p = directory / name
            if p.is_file():
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    matches.append(p)
    if not matches:
        names_str = ", ".join(RAW_DATASET_NAMES)
        raise FileNotFoundError(f"Dataset not found. Looked for ({names_str}) inside Data/ or Data/raw/.")
    return matches[0]


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def init_detector():
    global _detector
    _detector = LanguageDetectorBuilder.from_all_spoken_languages().build()


def detect(text):
    if not text or not text.strip():
        return "unknown", 0.0, 0.0
    values = _detector.compute_language_confidence_values(text.strip())
    if not values:
        return "unknown", 0.0, 0.0
    first = values[0]
    second = float(values[1].value) if len(values) > 1 else 0.0
    return first.language.iso_code_639_1.name.lower(), float(first.value), second


def code_switching(text):
    sentences = [part.strip() for part in re.split(r"[.!?\n]+", text) if len(part.split()) >= 4]
    if len(sentences) < 2:
        return False
    languages = set()
    for sentence in sentences:
        language, confidence, _ = detect(sentence)
        if confidence >= SENTENCE_CONFIDENCE_THRESHOLD:
            languages.add(language)
    return len(languages) > 1


def classify_one(item):
    row_id, subject, body = item
    subject = "" if pd.isna(subject) else str(subject).strip()
    body = "" if pd.isna(body) else str(body).strip()
    if not body:
        return row_id, "unknown", 0.0, "MANUAL_REVIEW", "missing_customer_body", "", 0.0, False, False
    language, confidence, runner_up = detect(body)
    if len(body) < MIN_CHAR_LENGTH or len(body.split()) < MIN_WORD_COUNT:
        return row_id, language, confidence, "MANUAL_REVIEW", "short_customer_text", "", 0.0, False, False
    subject_language, subject_confidence, _ = detect(subject)
    disagreement = bool(subject and len(subject.split()) >= SUBJECT_MIN_WORDS and subject_confidence >= SUBJECT_CONFIDENCE_THRESHOLD and confidence >= CONFIDENCE_THRESHOLD and subject_language != language)
    mixed = code_switching(body)
    ambiguous = confidence < CONFIDENCE_THRESHOLD or confidence - runner_up < MARGIN_THRESHOLD
    if ambiguous:
        category, reason = "MANUAL_REVIEW", "low_confidence_or_ambiguous"
    elif disagreement:
        category, reason = "MANUAL_REVIEW", "subject_body_disagreement"
    elif mixed:
        category, reason = "MANUAL_REVIEW", "substantial_code_switching"
    elif language == "en":
        category, reason = "ENGLISH_CANDIDATE", ""
    else:
        category, reason = "NON_ENGLISH_CANDIDATE", ""
    return row_id, language, confidence, category, reason, subject_language, subject_confidence, disagreement, mixed


def markdown_table(rows, headings):
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
    lines.extend("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in row) + " |" for row in rows)
    return "\n".join(lines)


def main():
    start = time.time()
    root = get_root()
    raw_path = find_dataset(root)
    processed = root / "Data" / "Processed" / "sara"
    reports = root / "Reports" / "sara"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    original_hash = checksum(raw_path)
    raw = pd.read_csv(raw_path)
    required = ["body", "queue", "priority"]
    missing_columns = [column for column in required if column not in raw.columns]
    if missing_columns:
        raise ValueError(f"Required columns missing: {missing_columns}")
    if raw.empty:
        raise ValueError("The input dataset is empty.")
    if "source_row_id" in raw.columns:
        raise ValueError("The raw dataset already contains 'source_row_id'; please resolve this column before running.")
    records = [(index, raw["subject"].iloc[index] if "subject" in raw.columns else None, raw["body"].iloc[index]) for index in range(len(raw))]
    workers = min(4, cpu_count() or 1)
    print(f"Loaded dataset: {raw_path.relative_to(root).as_posix()} ({len(raw):,} rows)", flush=True)
    print(f"Starting language detection across {workers} parallel workers...", flush=True)
    results = []
    if workers > 1 and len(records) > 100:
        with Pool(workers, initializer=init_detector) as pool:
            for idx, res in enumerate(pool.imap(classify_one, records, chunksize=100), start=1):
                results.append(res)
                if idx % 5000 == 0 or idx == len(records):
                    print(f"  Processed {idx:,} / {len(records):,} tickets ({100 * idx / len(records):.1f}%)...", flush=True)
    else:
        init_detector()
        for idx, record in enumerate(records, start=1):
            results.append(classify_one(record))
            if idx % 5000 == 0 or idx == len(records):
                print(f"  Processed {idx:,} / {len(records):,} tickets ({100 * idx / len(records):.1f}%)...", flush=True)
    columns = ["source_row_id", "predicted_language", "detection_confidence", "language_filter_category", "review_reason", "subject_language", "subject_confidence", "subject_body_disagreement", "is_code_switched"]
    metadata = pd.DataFrame(results, columns=columns)
    combined = pd.concat([pd.Series(range(len(raw)), name="source_row_id"), raw.reset_index(drop=True), metadata.drop(columns="source_row_id")], axis=1)
    english = combined.loc[combined["language_filter_category"] == "ENGLISH_CANDIDATE"].copy()
    review = combined.loc[combined["language_filter_category"] == "MANUAL_REVIEW"].copy()
    non_english_count = int((combined["language_filter_category"] == "NON_ENGLISH_CANDIDATE").sum())
    english_path = processed / "english_candidates.csv"
    review_path = processed / "manual_review.csv"
    english.to_csv(english_path, index=False, encoding="utf-8-sig")
    review.to_csv(review_path, index=False, encoding="utf-8-sig")
    categories = combined["language_filter_category"].value_counts()
    reasons = review["review_reason"].value_counts()
    languages = combined["predicted_language"].value_counts()
    total = len(raw)
    tests = {
        "Every original row classified exactly once": len(combined) == total and combined["source_row_id"].is_unique,
        "All categories are valid": combined["language_filter_category"].isin(["ENGLISH_CANDIDATE", "NON_ENGLISH_CANDIDATE", "MANUAL_REVIEW"]).all(),
        "Category counts add up to original row count": len(english) + len(review) + non_english_count == total,
        "English output contains English candidates only": english["language_filter_category"].eq("ENGLISH_CANDIDATE").all(),
        "Manual review output contains review records only": review["language_filter_category"].eq("MANUAL_REVIEW").all(),
        "Confidence scores are within 0 and 1": combined["detection_confidence"].between(0, 1).all(),
        "Original column values are preserved": all(combined[column].equals(raw[column].reset_index(drop=True)) for column in raw.columns),
        "Original raw file is unchanged": checksum(raw_path) == original_hash,
        "English queue and priority unchanged": all(english[col].equals(raw.loc[english.index, col]) for col in ["queue", "priority"]),
        "Review queue and priority unchanged": all(review[col].equals(raw.loc[review.index, col]) for col in ["queue", "priority"]),
    }
    missing = raw.isna().sum()
    duplicates_full = int(raw.duplicated().sum())
    duplicates_body = int(raw["body"].dropna().duplicated().sum())
    duplicates_subject_body = int(raw[[c for c in ["subject", "body"] if c in raw.columns]].drop_duplicates().shape[0])
    report = [
        "# Language Filtering and Data Inspection — Handoff Report",
        "",
        "## 1. Purpose and next step",
        "",
        "This stage inspects the original support-ticket dataset, detects the language of the customer-written body, and selects high-confidence English records for the next preprocessing stage. The raw file is not edited. The existing language label, agent answer, and classification labels are not used as language-detection evidence.",
        "",
        "**Next input:** `Data/Processed/sara/english_candidates.csv`. Review `Data/Processed/sara/manual_review.csv` separately before deciding whether to include any of its rows. Do not automatically append manual-review records.",
        "",
        "## 2. Source data and integrity",
        "",
        f"- Source file: `{raw_path.relative_to(root).as_posix()}`",
        f"- Source records: {total:,}",
        f"- Source columns: {len(raw.columns)}",
        f"- File size: {raw_path.stat().st_size:,} bytes",
        f"- SHA-256: `{original_hash}`",
        f"- Original file unchanged: {'YES' if tests['Original raw file is unchanged'] else 'NO'}",
        f"- Original columns: {', '.join('`' + str(c) + '`' for c in raw.columns)}",
        "",
        "## 3. Prediction targets and class distributions",
        "",
        "The project will later predict `queue` (department) and `priority` (urgency). Both target columns remain unchanged. The candidate text inputs are `subject` and `body`. This script only filters languages; it does not train a prediction model. Never use `queue`, `priority`, or the agent-written `answer` as complaint text features.",
        "",
        "### Queue distribution",
        "",
        markdown_table([(str(v), int(raw["queue"].value_counts(dropna=False).get(v, 0)), int(english["queue"].value_counts(dropna=False).get(v, 0)), int(review["queue"].value_counts(dropna=False).get(v, 0))) for v in raw["queue"].value_counts(dropna=False).index], ["Queue", "Raw", "English", "Manual review"]),
        "",
        "### Priority distribution",
        "",
        markdown_table([(str(v), int(raw["priority"].value_counts(dropna=False).get(v, 0)), int(english["priority"].value_counts(dropna=False).get(v, 0)), int(review["priority"].value_counts(dropna=False).get(v, 0))) for v in raw["priority"].value_counts(dropna=False).index], ["Priority", "Raw", "English", "Manual review"]),
        "",
        f"- English records missing queue: {int(english['queue'].isna().sum()):,}",
        f"- English records missing priority: {int(english['priority'].isna().sum()):,}",
        "",
        "## 4. Missing values by column",
        "",
        markdown_table([(col, int(missing[col]), f"{100 * missing[col] / total:.2f}%") for col in raw.columns], ["Column", "Missing", "Percentage"]),
        "",
        "Missing values are reported only; this stage does not fill or remove them.",
        "",
        "## 5. Duplicate inspection",
        "",
        f"- Duplicate complete rows beyond the first occurrence: {duplicates_full:,}",
        f"- Duplicate non-null body values beyond the first occurrence: {duplicates_body:,}",
        f"- Unique subject/body combinations: {duplicates_subject_body:,}",
        "- Duplicates are not removed in this stage.",
        "",
        "## 6. Language detection rules",
        "",
        "- Detector: Lingua, all supported spoken languages.",
        "- Primary evidence: `body`; `subject` is checked independently for disagreements.",
        f"- Minimum body length: {MIN_CHAR_LENGTH} characters and {MIN_WORD_COUNT} whitespace-separated words.",
        f"- Minimum detector relative confidence: {CONFIDENCE_THRESHOLD:.2f}.",
        f"- Minimum difference between the first and second language scores: {MARGIN_THRESHOLD:.2f}.",
        f"- Subject/body disagreement is flagged when the subject has at least {SUBJECT_MIN_WORDS} words and both relevant confidence scores reach their thresholds.",
        "- Substantial sentence-level language mixing is flagged for review.",
        "- Confidence scores are relative detector scores, not verified probabilities of correctness.",
        "- English candidates pass the rules and have predicted language `en`; non-English candidates are excluded from the next English-only stage; uncertain records go to manual review.",
        "",
        "## 7. Classification results",
        "",
        markdown_table([(category, int(categories.get(category, 0)), f"{100 * categories.get(category, 0) / total:.2f}%") for category in ["ENGLISH_CANDIDATE", "NON_ENGLISH_CANDIDATE", "MANUAL_REVIEW"]], ["Category", "Rows", "Share"]),
        "",
        "## 8. Detected languages",
        "",
        markdown_table([(language, int(count), f"{100 * count / total:.2f}%") for language, count in languages.items()], ["Language code", "Rows", "Share"]),
        "",
        "## 9. Manual review breakdown",
        "",
        markdown_table([(reason, int(count)) for reason, count in reasons.items()] or [("None", 0)], ["Reason", "Rows"]),
        "",
        "Review records with missing or short text, low confidence, subject/body disagreement, or mixed languages. Confirm the actual language by examining the customer body and subject. Only manually verified English records should be added to the next-stage input, and any such decision should be documented.",
        "",
        "## 10. Files produced",
        "",
        f"- `Data/Processed/sara/english_candidates.csv`: {len(english):,} records; the next preprocessing input.",
        f"- `Data/Processed/sara/manual_review.csv`: {len(review):,} records; separate manual verification queue.",
        "- `Reports/sara/language_filtering_report.md`: this complete report.",
        "- Non-English records are counted in this report but are not exported separately.",
        "- Both CSV files retain all original columns and add `source_row_id` and language-detection metadata.",
        "",
        "## 11. Validation checks",
        "",
        markdown_table([(name, "PASS" if passed else "FAIL") for name, passed in tests.items()], ["Test", "Result"]),
        "",
        f"**Overall validation: {'PASS' if all(tests.values()) else 'FAIL'}**",
        "",
        "## 12. Handoff instructions for the next team member",
        "",
        "1. Read `Data/Processed/sara/english_candidates.csv`, not the raw multilingual dataset.",
        "2. Keep `source_row_id` so records can be traced back to the original dataset.",
        "3. Inspect missing values and duplicates before choosing how to handle them; they were not fixed in this stage.",
        "4. Perform the agreed next preprocessing operations and save the new result in a different student-specific folder under `Data/Processed/`.",
        "5. Keep `queue` and `priority` as separate target labels for future prediction; do not use them or `answer` as input complaint text.",
        "6. Keep `manual_review.csv` separate until its records have been manually checked.",
        "",
        f"Execution time: {time.time() - start:.1f} seconds.",
    ]
    report_path = reports / "language_filtering_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"English candidates: {len(english):,} -> {english_path}")
    print(f"Manual review: {len(review):,} -> {review_path}")
    print(f"Non-English excluded: {non_english_count:,}")
    print(f"Report: {report_path}")
    print(f"Validation: {'PASS' if all(tests.values()) else 'FAIL'}")
    if not all(tests.values()):
        raise RuntimeError("Validation failed. See the report for details.")


if __name__ == "__main__":
    freeze_support()
    main()
