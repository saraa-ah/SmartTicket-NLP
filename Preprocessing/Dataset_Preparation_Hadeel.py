"""
SmartTicket-NLP | Stage 4: NLP Processing & Dataset Preparation (corrected version)
Contributor: Hadeel

Input:
    Data/Processed/text_cleaning_processed.csv.gz        (Stage 3 output, exact name)

Outputs (the extension of each dataset is chosen automatically, see below):
    Data/Processed/train_Hadeel.csv   or  train_Hadeel.csv.gz
    Data/Processed/test_Hadeel.csv    or  test_Hadeel.csv.gz
    Reports/Dataset_Preparation_Hadeel.md

Format rule: each dataset is serialised to UTF-8 in memory first. If it is
<= 25 MiB it is saved as plain .csv, otherwise as .csv.gz. The rule is applied
independently to train and test; the other extension is never written.

Run (from any working directory):
    python -m pip install -r Preprocessing/requirements_Hadeel.txt
    python -m spacy download en_core_web_sm
    python Preprocessing/Dataset_Preparation_Hadeel.py
    python Preprocessing/Validate_Preprocessing_Hadeel.py

Workflow:
    1. Load and validate the Stage 3 file (read with keep_default_na=False).
    2. Inspect both target labels and the joint queue x priority table.
    3. Run pretrained spaCy on every row (tokens, lemmas, processed text).
       spaCy is pretrained and learns nothing from this data, so doing this
       before the split cannot leak information.
    4. Build similarity graphs with several measures (cleaned text and
       processed text; word TF-IDF unigrams / 1-2-grams; character 3-5-grams),
       compare grouping strategies at several thresholds, and apply the FROZEN
       grouping configuration GROUPING_SPEC.
    5. Split 80/20 with StratifiedGroupKFold (5 folds, 1 fold = test),
       stratified by queue x priority, keeping every group in one split.
    6. Investigate conflicting-label groups (labels are never changed).
    7. Validate, write the two datasets, re-read them, write the report.

Out of scope (later stages): TF-IDF/CountVectorizer features, feature selection,
class balancing, model training. For model development use group-aware
cross-validation INSIDE the training file (column group_id), and keep the test
file for the final evaluation only.
"""

from pathlib import Path
from collections import Counter
import hashlib
import importlib.metadata as importlib_metadata
import json
import platform
import re
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

SCRIPT_NAME = "Preprocessing/Dataset_Preparation_Hadeel.py"
ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "Rerun_Results" / "Data" / "Processed" / "text_cleaning_processed_Safa.csv.gz"
TRAIN_STEM = ROOT / "Rerun_Results" / "Data" / "Processed" / "train_Hadeel"   # + .csv or .csv.gz
TEST_STEM = ROOT / "Rerun_Results" / "Data" / "Processed" / "test_Hadeel"     # + .csv or .csv.gz
REPORT = ROOT / "Rerun_Results" / "Reports" /  "Preprocessing" / "Dataset_Preparation_Hadeel.md"
LEGACY_VALIDATION_FILES = (
    ROOT / "Rerun_Results" / "Data" / "Processed" / "validation_Hadeel.csv.gz",
    ROOT / "Rerun_Results" / "Data" / "Processed" / "validation_Hadeel.csv",
)

SIZE_LIMIT_BYTES = 25 * 1024 * 1024   # 25 MiB: plain .csv up to here, .csv.gz above

RANDOM_STATE = 42
TARGET_COLUMNS = ("queue", "priority")
EXPECTED_PRIORITIES = {"low", "medium", "high"}
EXPECTED_QUEUES = {
    "Technical Support", "Product Support", "Customer Service", "IT Support",
    "Billing and Payments", "Returns and Exchanges",
    "Service Outages and Maintenance", "Sales and Pre-Sales",
    "Human Resources", "General Inquiry",
}
ID_COLUMN = "source_row_id"
TEXT_COLUMN = "cleaned_text"
STAGE3_TEXT_COLUMNS = ("cleaned_subject", "cleaned_body", "cleaned_text")
NLP_COLUMNS = ("tokens", "lemmatized_text", "processed_text")
GROUP_COLUMNS = ("group_id", "label_conflict_group")

# Columns kept for traceability/auditing but NOT allowed as model inputs.
EXCLUDED_FROM_MODEL_INPUTS = {
    "answer": "written after the ticket is handled (post-resolution)",
    "type": "not verified to exist when a ticket is submitted",
    **{f"tag_{i}": "not verified to exist when a ticket is submitted" for i in range(1, 9)},
    "language": "unreliable metadata (disagrees with detected language)",
    "version": "metadata, no text content",
    "source_row_id": "identifier, for traceability only",
    "predicted_language": "language-detection metadata",
    "detection_confidence": "language-detection metadata",
    "english_confidence": "language-detection metadata",
    "language_filter_category": "language-detection metadata",
    "filter_reason": "language-detection metadata",
    "detection_evidence": "language-detection metadata",
    "group_id": "split/cross-validation grouping key, not a feature",
    "label_conflict_group": "audit flag, not a feature",
    "queue": "target (never an input for predicting priority)",
    "priority": "target (never an input for predicting queue)",
}
RECOMMENDED_TEXT_COLUMNS = ("cleaned_text", "processed_text", "cleaned_subject", "cleaned_body")

# ---- Split: 5 equal-sized folds, fold TEST_FOLD is the test set -> ~80/20 ----
N_FOLDS = 5
TEST_FOLD = 0
SPLIT_TARGETS = {"train": 0.80, "test": 0.20}
SPLIT_TOLERANCE = 0.01          # absolute tolerance on split fractions
RARE_CLASS_FRACTION = 0.02
RARE_CELL_COUNT = 100
SMALL_TEST_CELL = 10            # warn if a test queue x priority cell is smaller

# ---- Similarity measures used to build leakage groups (never used as features) ----
# name -> (text column, TfidfVectorizer arguments)
SIMILARITY_MEASURES = {
    "W1_proc": ("processed_text", dict(sublinear_tf=True)),                       # word unigrams, processed text
    "W12_clean": ("cleaned_text", dict(ngram_range=(1, 2), sublinear_tf=True)),   # word 1-2-grams, cleaned text
    "C35_clean": ("cleaned_text", dict(analyzer="char_wb", ngram_range=(3, 5),
                                       sublinear_tf=True, min_df=2)),             # character 3-5-grams
}
MIN_EDGE_SIMILARITY = 0.60      # smallest similarity stored (lowest threshold studied)

# FROZEN grouping configuration: a pair is linked if ANY listed measure reaches
# its threshold; connected components are the groups. Chosen after the
# comparison in STUDY_STRATEGIES (section "Near-duplicate grouping" of the report).
# The choice uses only text similarity and labels, never model performance.
GROUPING_SPEC = (("W1_proc", 0.70), ("W12_clean", 0.70), ("C35_clean", 0.70))

STUDY_STRATEGIES = {
    "A: word 1-2-grams, cleaned text >= 0.70 (closest to the old method)": (("W12_clean", 0.70),),
    "B: word unigrams, processed text >= 0.70": (("W1_proc", 0.70),),
    "C: all three measures >= 0.60": (("W1_proc", 0.60), ("W12_clean", 0.60), ("C35_clean", 0.60)),
    "D: all three measures >= 0.65": (("W1_proc", 0.65), ("W12_clean", 0.65), ("C35_clean", 0.65)),
    "E: all three measures >= 0.70 (SELECTED)": GROUPING_SPEC,
}
RESIDUAL_THRESHOLDS = (0.60, 0.70, 0.80, 0.90, 0.95)
MAX_GROUP_FRACTION = 0.05       # warn if the largest group exceeds 5% of all rows

# ---- spaCy ----
SPACY_MODEL = "en_core_web_sm"
SPACY_BATCH_SIZE = 256
SPACY_DISABLE = ("parser", "ner")

PLACEHOLDER_RE = re.compile(r"<[a-z_]+>")
PLACEHOLDERS = ("<email>", "<name>", "<tel_num>", "<acc_num>")

# ---- Stopword policy: protected words are NEVER removed ----
PROTECTED_NEGATION = {
    "no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither",
    "nor", "without", "cannot", "n't", "n’t", "nt",
}
PROTECTED_INTENT_AND_MODALITY = {
    "please", "can", "could", "would", "should", "must", "will", "may",
    "might", "need", "want", "if", "unless", "whether", "because", "but",
    "however", "although", "instead", "only", "else",
}
PROTECTED_URGENCY_AND_TIME = {
    "now", "already", "still", "yet", "again", "always", "once", "ever",
    "before", "after", "until", "during", "since", "first", "last", "next",
    "often", "sometimes", "soon", "immediately", "anymore",
    "serious",                       # added: urgency/severity word removed by spaCy's list
}
PROTECTED_TROUBLESHOOTING = {
    "up", "down", "off", "out", "back", "over", "under", "through",
    "between", "within", "across", "via", "per", "too", "very", "enough",
    "full", "keep", "make", "become", "seem", "several", "many", "much",
    "more", "most", "less", "few", "all", "any", "every", "each", "both",
    "other", "another", "same", "such", "why", "how", "what", "when",
    "where", "which", "who", "whom",
}
# Added in this version (found in the audit / reviewed for ticket meaning):
# verbs and nouns that carry meaning in support tickets ("api call", "file name",
# "show error", "using"/"used" -> "use", billing "amount", UI position words).
PROTECTED_DOMAIN_TERMS = {
    "call", "show", "name", "use", "used", "using", "uses",
    "move", "amount", "top", "bottom", "front", "side", "empty",
}
PROTECTED_TERMS = (
    PROTECTED_NEGATION
    | PROTECTED_INTENT_AND_MODALITY
    | PROTECTED_URGENCY_AND_TIME
    | PROTECTED_TROUBLESHOOTING
    | PROTECTED_DOMAIN_TERMS
)
EXTRA_STOPWORDS = set()      # empty on purpose: frequent boilerplate is left to the vectoriser
KEEP_PUNCTUATION_IN_PROCESSED = {"?", "!"}
KEEP_SURFACE_IF_NON_ALPHA = True
IDENTIFIER_CHARS_RE = re.compile(r"[\d_\-/.\\@#:+]")

PACKAGES_TO_RECORD = ("numpy", "scipy", "pandas", "scikit-learn", "spacy", "en_core_web_sm")


# ==================================================
# 2. ERROR TYPES AND CHECK HELPERS
# ==================================================

class CriticalValidationError(RuntimeError):
    """Raised when a critical check fails and the pipeline must stop."""


PASS, FAIL, WARNING = "PASS", "FAIL", "WARNING"


def make_check(name, passed, detail="", critical=True):
    status = PASS if bool(passed) else (FAIL if critical else WARNING)
    return {"name": name, "status": status, "detail": detail}


def raise_if_critical_failures(checks, stage):
    failed = [c for c in checks if c["status"] == FAIL]
    if failed:
        lines = "; ".join(f"{c['name']} ({c['detail']})" for c in failed)
        raise CriticalValidationError(f"{stage}: critical check(s) failed: {lines}")


def checks_table(checks):
    rows = ["| Check | Result | Detail |", "|---|---|---|"]
    for c in checks:
        rows.append(f"| {c['name']} | {c['status']} | {str(c['detail']).replace('|', '/')} |")
    return "\n".join(rows)


def status_summary(checks):
    return {s: sum(1 for c in checks if c["status"] == s) for s in (PASS, WARNING, FAIL)}


# ==================================================
# 3. I/O HELPERS
# ==================================================

def read_dataset(path):
    """Single loading strategy for every CSV of this project.

    keep_default_na=False keeps empty strings (e.g. empty subjects) as "" instead
    of NaN; utf-8-sig removes the BOM; gzip is detected from the extension.
    """
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, low_memory=False)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def size_mib(path):
    return Path(path).stat().st_size / (1024 * 1024)


def relpath(path):
    try:
        return Path(path).relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def write_dataset(frame, stem):
    """Serialise to UTF-8 first, then pick .csv (<= 25 MiB) or .csv.gz (> 25 MiB).

    Never leaves both extensions on disk. Returns a dict describing the result.
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    text = frame.to_csv(index=False, lineterminator="\n")
    payload = b"\xef\xbb\xbf" + text.encode("utf-8")          # UTF-8 with BOM
    plain, packed = stem.with_name(stem.name + ".csv"), stem.with_name(stem.name + ".csv.gz")
    if len(payload) <= SIZE_LIMIT_BYTES:
        final, other = plain, packed
        final.write_bytes(payload)
    else:
        final, other = packed, plain
        frame.to_csv(final, index=False, encoding="utf-8-sig", lineterminator="\n",
                     compression={"method": "gzip", "mtime": 0})
    if other.exists():
        other.unlink()                                         # no duplicate copy in another format
    return {"path": final, "format": final.suffixes[-1] if final.suffix == ".csv" else ".csv.gz",
            "serialized_bytes": len(payload), "file_bytes": final.stat().st_size}


def package_versions():
    out = {}
    for name in PACKAGES_TO_RECORD:
        try:
            out[name] = importlib_metadata.version(name.replace("_", "-") if name == "en_core_web_sm" else name)
        except importlib_metadata.PackageNotFoundError:
            try:
                out[name] = importlib_metadata.version(name)
            except importlib_metadata.PackageNotFoundError:
                out[name] = "not installed"
    return out


# ==================================================
# 4. INPUT VALIDATION AND LABEL INSPECTION
# ==================================================

def validate_input(df):
    required = list(TARGET_COLUMNS) + [ID_COLUMN] + list(STAGE3_TEXT_COLUMNS)
    missing = [c for c in required if c not in df.columns]
    checks = [
        make_check("Required columns exist", not missing,
                   f"missing: {missing}" if missing else f"{len(required)} required columns found"),
        make_check("Dataset is not empty", len(df) > 0, f"{len(df):,} rows"),
    ]
    raise_if_critical_failures(checks, "Input validation")
    ids = df[ID_COLUMN]
    checks.append(make_check(f"{ID_COLUMN} is unique", ids.is_unique,
                             f"{ids.nunique():,} unique of {len(ids):,}"))
    checks.append(make_check(f"{ID_COLUMN} is numeric with no missing values",
                             pd.to_numeric(ids, errors="coerce").notna().all(), ""))
    for col in STAGE3_TEXT_COLUMNS:
        checks.append(make_check(f"{col}: all values are strings",
                                 df[col].map(lambda v: isinstance(v, str)).all(), ""))
    empty_text = int((df[TEXT_COLUMN].str.strip() == "").sum())
    checks.append(make_check("cleaned_text has no empty rows", empty_text == 0, f"{empty_text} empty rows"))
    empty_subject = int((df["cleaned_subject"].str.strip() == "").sum())
    checks.append(make_check("Empty cleaned_subject rows (informational)", True,
                             f"{empty_subject:,} rows; kept as empty strings"))
    for col in TARGET_COLUMNS:
        checks.append(make_check(f"{col}: no NaN after loading", df[col].map(lambda v: isinstance(v, str)).all(), ""))
    raise_if_critical_failures(checks, "Input validation")
    return checks


def inspect_label(df, column):
    series = df[column]
    as_text = series.astype(str)
    normalized = as_text.str.strip().str.lower().str.replace(r"[\s_\-]+", " ", regex=True)
    variants = pd.DataFrame({"raw": as_text, "norm": normalized}).groupby("norm")["raw"].nunique()
    counts = series.value_counts()
    total = int(counts.sum())
    table = pd.DataFrame({"class": counts.index, "count": counts.values, "percent": counts.values / total * 100})
    return {
        "column": column,
        "dtype": str(series.dtype),
        "missing": int(series.isna().sum()),
        "empty": int((as_text == "").sum()),
        "padded": int((as_text != as_text.str.strip()).sum()),
        "inconsistent_formats": variants[variants > 1].index.tolist(),
        "n_classes": int(len(table)),
        "table": table,
        "majority": (table.iloc[0]["class"], int(table.iloc[0]["count"]), float(table.iloc[0]["percent"])),
        "minority": (table.iloc[-1]["class"], int(table.iloc[-1]["count"]), float(table.iloc[-1]["percent"])),
        "imbalance_ratio": float(table.iloc[0]["count"] / table.iloc[-1]["count"]),
        "rare": table[table["count"] / total < RARE_CLASS_FRACTION]["class"].tolist(),
    }


def label_checks(info, df):
    col = info["column"]
    expected = EXPECTED_PRIORITIES if col == "priority" else EXPECTED_QUEUES
    unexpected = sorted(set(df[col].astype(str)) - expected)
    return [
        make_check(f"{col}: no missing values", info["missing"] == 0, f"{info['missing']} missing"),
        make_check(f"{col}: no empty labels", info["empty"] == 0, f"{info['empty']} empty"),
        make_check(f"{col}: no leading/trailing spaces", info["padded"] == 0, f"{info['padded']} rows"),
        make_check(f"{col}: no capitalization/format variants", not info["inconsistent_formats"],
                   str(info["inconsistent_formats"]) if info["inconsistent_formats"] else "none"),
        make_check(f"{col}: only the expected {len(expected)} class names", not unexpected,
                   f"unexpected: {unexpected}" if unexpected else f"{info['n_classes']} classes"),
    ]


def joint_label_analysis(df):
    crosstab = pd.crosstab(df["queue"], df["priority"])
    cells = crosstab.stack().rename("count").reset_index().sort_values("count").reset_index(drop=True)
    min_cell = int(cells["count"].min())
    return {
        "crosstab": crosstab, "cells": cells, "n_cells": int(len(cells)), "min_cell": min_cell,
        "rare_cells": cells[cells["count"] < RARE_CELL_COUNT],
        "empty_cells": int((cells["count"] == 0).sum()),
        "joint_feasible": min_cell >= N_FOLDS,   # each fold can hold at least one row of every cell
    }


# ==================================================
# 5. SPACY PROCESSING (applied to every row before grouping)
# ==================================================

def load_spacy_pipeline():
    try:
        import spacy
    except ImportError as exc:
        raise CriticalValidationError("spaCy is not installed. Run: python -m pip install -r "
                                      "Preprocessing/requirements_Hadeel.txt") from exc
    try:
        nlp = spacy.load(SPACY_MODEL, disable=list(SPACY_DISABLE))
    except OSError as exc:
        raise CriticalValidationError(f"spaCy model '{SPACY_MODEL}' is not installed. "
                                      f"Run: python -m spacy download {SPACY_MODEL}") from exc
    from spacy.language import Language

    # Keep the project-specific lemma convention identical in every stage.
    # spaCy's English rule lemmatizer may map the noun "data" to "datum";
    # the SmartTicket-NLP datasets intentionally preserve the surface lemma.
    lemma_pin_component = "smartticket_lemma_pins"
    if not Language.has_factory(lemma_pin_component):
        @Language.component(lemma_pin_component)
        def smartticket_lemma_pins(doc):
            for token in doc:
                if token.lower_ == "data" and token.lemma_ != "data":
                    token.lemma_ = "data"
            return doc

    if "protect_placeholders" not in nlp.pipe_names:
        @Language.component("protect_placeholders")
        def protect_placeholders(doc):
            spans = []
            for match in PLACEHOLDER_RE.finditer(doc.text):
                span = doc.char_span(match.start(), match.end(), alignment_mode="expand")
                if span is not None and len(span) > 1:
                    spans.append(span)
            if spans:
                with doc.retokenize() as retokenizer:
                    for span in spans:
                        retokenizer.merge(span, attrs={"LEMMA": span.text})
            return doc

        nlp.add_pipe("protect_placeholders", first=True)
    if lemma_pin_component not in nlp.pipe_names:
        nlp.add_pipe(lemma_pin_component, after="lemmatizer")
    return nlp


def build_stopword_set(nlp):
    base = {w.lower() for w in nlp.Defaults.stop_words}
    return (base - {p.lower() for p in PROTECTED_TERMS}) | {w.lower() for w in EXTRA_STOPWORDS}


def is_placeholder(text):
    return PLACEHOLDER_RE.fullmatch(text) is not None


def choose_lemma(token):
    surface = token.text.lower()
    if is_placeholder(surface):
        return surface
    if KEEP_SURFACE_IF_NON_ALPHA and IDENTIFIER_CHARS_RE.search(surface):
        return surface
    lemma = (token.lemma_ or "").strip().lower()
    return lemma if lemma else surface


def process_doc(doc, stopwords):
    """Return (tokens, lemmas, processed_tokens) for one spaCy Doc."""
    tokens, lemmas, processed = [], [], []
    for token in doc:
        if token.is_space:
            continue
        surface = token.text
        lemma = choose_lemma(token)
        tokens.append(surface)
        lemmas.append(lemma)
        lower = surface.lower()
        if is_placeholder(lower):
            processed.append(lower)
        elif token.is_punct or all(not ch.isalnum() for ch in lower):
            if lower in KEEP_PUNCTUATION_IN_PROCESSED:
                processed.append(lower)
        elif lower in PROTECTED_TERMS or lemma in PROTECTED_TERMS:
            # Surface/lemma consistency: a protected token is always kept, as its
            # lemma if the lemma is protected ("using" -> "use", "n't" -> "not"),
            # otherwise as its lowercase surface form.
            processed.append(lemma if lemma in PROTECTED_TERMS else lower)
        elif lower in stopwords or lemma in stopwords:
            continue
        else:
            processed.append(lemma)
    return tokens, lemmas, processed


def apply_nlp(frame, nlp, stopwords):
    out = frame.copy()
    texts = [t if isinstance(t, str) and t.strip() else "" for t in out[TEXT_COLUMN].tolist()]
    token_json, lemma_text, processed_text = [], [], []
    for doc in nlp.pipe(texts, batch_size=SPACY_BATCH_SIZE):
        tokens, lemmas, processed = process_doc(doc, stopwords)
        token_json.append(json.dumps(tokens, ensure_ascii=False))
        lemma_text.append(" ".join(lemmas))
        processed_text.append(" ".join(processed))
    out["tokens"] = token_json
    out["lemmatized_text"] = lemma_text
    out["processed_text"] = processed_text
    return out


# (input, tokens expected in lemmas, expected in processed, must NOT be in processed)
NLP_EXAMPLES = [
    ("i can't log in and it doesn't work", ["not"], ["not"], []),
    ("the printer cannot connect, no connection at all", ["cannot"], [], []),
    ("error 0x80070005 on ubuntu 22.04 lts", ["0x80070005", "22.04"], ["0x80070005", "22.04", "ubuntu"], []),
    ("please call <name> at <tel_num> about <acc_num>", ["<name>", "<tel_num>", "<acc_num>"],
     ["call", "<name>", "<tel_num>", "<acc_num>"], []),
    ("the servers were crashing and the users had problems", ["server", "user", "problem"],
     ["server", "user", "problem"], ["the", "were"]),
    ("this is urgent! the system never starts without a password", ["never", "without"],
     ["urgent", "never", "without", "!"], ["this", "is"]),
    ("this is a serious problem and we are using the old system", ["serious"],
     ["serious", "use", "problem"], ["this", "is", "we"]),
]


def nlp_example_checks(nlp, stopwords):
    checks = []
    for text, in_lemma, in_processed, not_in_processed in NLP_EXAMPLES:
        tokens, lemmas, processed = process_doc(nlp(text), stopwords)
        lemma_set, processed_set = set(lemmas), set(processed)
        problems = []
        for expected in in_lemma:
            if expected == "cannot":
                if not ({"can", "not"} <= lemma_set or "cannot" in lemma_set):
                    problems.append("cannot lost in lemmas")
            elif expected not in lemma_set:
                problems.append(f"'{expected}' missing from lemmas")
        problems += [f"'{w}' missing from processed" for w in in_processed if w not in processed_set]
        problems += [f"'{w}' should be removed" for w in not_in_processed if w in processed_set]
        checks.append(make_check(f"Example: {text[:48]}", not problems, "; ".join(problems) or "behaves as designed"))
    return checks


def protected_consistency(processed_frame):
    """Exact count check of protected words.

    For every aligned (token, lemma) pair whose lowercase surface or lemma is a
    protected term, the word that must appear in processed_text is the lemma if
    the lemma is protected, else the surface. The multiset of those words must
    equal the multiset of protected words found in processed_text.
    """
    expected, found = Counter(), Counter()
    for tok_json, lem_text, proc_text in zip(processed_frame["tokens"],
                                              processed_frame["lemmatized_text"],
                                              processed_frame["processed_text"]):
        toks, lems = json.loads(tok_json), lem_text.split()
        for tok, lem in zip(toks, lems):
            low = tok.lower()
            if is_placeholder(low) or not any(ch.isalnum() for ch in low):
                continue
            if lem in PROTECTED_TERMS:
                expected[lem] += 1
            elif low in PROTECTED_TERMS:
                expected[low] += 1
        found.update(w for w in proc_text.split() if w in PROTECTED_TERMS)
    diff = {w: (expected[w], found[w]) for w in set(expected) | set(found) if expected[w] != found[w]}
    return diff, sum(expected.values())


def nlp_output_checks(original, processed, name):
    checks = []
    p = lambda text: f"{name}: {text}"
    checks.append(make_check(p("original Stage 3 columns unchanged"),
                             processed[list(original.columns)].equals(original), ""))
    for col in NLP_COLUMNS:
        checks.append(make_check(p(f"{col}: all values are strings"),
                                 processed[col].map(lambda v: isinstance(v, str)).all(), ""))

    def parse(value):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) and all(isinstance(t, str) for t in parsed) else None
        except (TypeError, ValueError):
            return None

    parsed = processed["tokens"].map(parse)
    checks.append(make_check(p("tokens: valid JSON arrays of strings"), parsed.map(lambda v: v is not None).all(), ""))
    checks.append(make_check(p("tokens: no empty token lists"), parsed.map(lambda v: bool(v)).all(), ""))
    checks.append(make_check(p("tokens: no whitespace-only tokens"),
                             not parsed.map(lambda v: any(not t.strip() for t in (v or []))).any(), ""))
    checks.append(make_check(p("lemmatized_text: token count equals tokens count"),
                             bool((processed["lemmatized_text"].str.split().str.len()
                                   == parsed.map(lambda v: len(v or []))).all()), ""))
    checks.append(make_check(
        p("lemmatized_text/processed_text: single spaces, no outer spaces"),
        bool(all((processed[c] == processed[c].str.replace(r"\s+", " ", regex=True).str.strip()).all()
                 for c in ("lemmatized_text", "processed_text"))), ""))
    empty_processed = int((processed["processed_text"] == "").sum())
    checks.append(make_check(p("processed_text: no empty rows"), empty_processed == 0,
                             f"{empty_processed} empty rows", critical=False))
    for ph in PLACEHOLDERS:
        before = int(original[TEXT_COLUMN].str.count(re.escape(ph)).sum())
        after = int(processed["processed_text"].str.count(re.escape(ph)).sum())
        checks.append(make_check(p(f"placeholder {ph} preserved"), before == after,
                                 f"cleaned_text={before}, processed_text={after}"))
    diff, total = protected_consistency(processed)
    checks.append(make_check(p("protected words (negation, urgency, intent, domain terms): exact counts kept"),
                             not diff, f"{total:,} protected tokens checked; mismatches: {diff}" if diff
                             else f"{total:,} protected tokens checked, 0 mismatches"))
    urgent = {"serious": 0}
    for tok_json, proc in zip(processed["tokens"], processed["processed_text"]):
        toks = [t.lower() for t in json.loads(tok_json)]
        urgent["serious"] += toks.count("serious") - proc.split().count("serious")
    checks.append(make_check(p("urgency word 'serious' never removed"), urgent["serious"] == 0,
                             f"{urgent['serious']} occurrences lost"))
    return checks


# ==================================================
# 6. SIMILARITY, NEAR-DUPLICATE GROUPS, CONFLICTS, SPLIT
# ==================================================

def normalize_for_exact_match(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def similar_edges(matrix, min_similarity, chunk=500):
    """All row pairs (i < j) with cosine similarity >= min_similarity (rows are L2-normalised)."""
    n = matrix.shape[0]
    transposed = matrix.T.tocsc()
    rows, cols, sims = [], [], []
    for start in range(0, n, chunk):
        block = (matrix[start:start + chunk] @ transposed).tocoo()
        keep = (block.data >= min_similarity) & ((block.row + start) < block.col)
        rows.append(block.row[keep] + start)
        cols.append(block.col[keep])
        sims.append(block.data[keep])
    return (np.concatenate(rows).astype(np.int64), np.concatenate(cols).astype(np.int64),
            np.concatenate(sims))


def build_all_edges(df):
    """Edge lists for every similarity measure. TF-IDF here is used ONLY to build
    leakage groups (IDF from all rows is acceptable for that); it is never saved
    and is not a feature."""
    edges = {}
    for name, (column, kwargs) in SIMILARITY_MEASURES.items():
        started = time.time()
        matrix = TfidfVectorizer(**kwargs).fit_transform(df[column]).tocsr()
        edges[name] = similar_edges(matrix, MIN_EDGE_SIMILARITY)
        print(f"  similarity {name}: {len(edges[name][0]):,} pairs >= {MIN_EDGE_SIMILARITY} "
              f"({time.time() - started:.0f}s)", flush=True)
    return edges


def exact_duplicate_edges(df):
    """Link rows with identical normalised cleaned_text or cleaned_body (always grouped)."""
    rows, cols = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    idx = np.arange(len(df))
    for column in ("cleaned_text", "cleaned_body"):
        key = df[column].map(normalize_for_exact_match).to_numpy()
        first = pd.Series(idx).groupby(key).transform("min").to_numpy()
        move = first != idx
        rows.append(first[move])
        cols.append(idx[move])
    return np.concatenate(rows), np.concatenate(cols)


def build_groups(n, edges, spec, exact_pairs):
    rows, cols = [exact_pairs[0]], [exact_pairs[1]]
    for name, threshold in spec:
        r, c, s = edges[name]
        keep = s >= threshold
        rows.append(r[keep])
        cols.append(c[keep])
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return connected_components(graph, directed=False)


def stratified_group_split(df, group_labels):
    """Return a boolean test mask: StratifiedGroupKFold over the joint label, fold TEST_FOLD = test."""
    strat = (df["queue"].astype(str) + "||" + df["priority"].astype(str)).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_of_row = np.full(len(df), -1, dtype=int)
    for fold, (_, held_out) in enumerate(splitter.split(np.zeros(len(df)), strat, group_labels)):
        fold_of_row[held_out] = fold
    return fold_of_row == TEST_FOLD


def residual_counts(edge_triplet, test_mask):
    """For each test row, the highest similarity to any TRAIN row (0 if below MIN_EDGE_SIMILARITY)."""
    r, c, s = edge_triplet
    cross = test_mask[r] != test_mask[c]
    r, c, s = r[cross], c[cross], s[cross]
    test_side = np.where(test_mask[r], r, c)
    best = np.zeros(len(test_mask))
    np.maximum.at(best, test_side, s)
    return best[test_mask]


def residual_table(edges, test_mask):
    n_test = int(test_mask.sum())
    rows = []
    for name in SIMILARITY_MEASURES:
        best = residual_counts(edges[name], test_mask)
        row = {"measure": name}
        for t in RESIDUAL_THRESHOLDS:
            k = int((best >= t).sum())
            row[f">= {t:.2f}"] = f"{k:,} ({k / n_test * 100:.2f}%)"
        rows.append(row)
    return pd.DataFrame(rows)


def study_strategies(df, edges, exact_pairs):
    """Compare grouping strategies WITHOUT using any model. Uses only text similarity and labels."""
    n = len(df)
    structure, residual = [], []
    for label, spec in STUDY_STRATEGIES.items():
        n_groups, labels = build_groups(n, edges, spec, exact_pairs)
        sizes = np.bincount(labels)
        test = stratified_group_split(df, labels)
        q = (df["queue"][test].value_counts(normalize=True) - df["queue"][~test].value_counts(normalize=True)).abs().max()
        pr = (df["priority"][test].value_counts(normalize=True) - df["priority"][~test].value_counts(normalize=True)).abs().max()
        cells = df[test].groupby(["queue", "priority"]).size()
        structure.append({
            "Strategy": label, "Groups": int(n_groups), "Largest group": int(sizes.max()),
            "Rows in multi-row groups": int(sizes[sizes > 1].sum()),
            "Test share (%)": round(test.mean() * 100, 2),
            "Max queue share gap (pp)": round(q * 100, 2), "Max priority share gap (pp)": round(pr * 100, 2),
            "Smallest test cell": int(cells.min()) if len(cells) else 0,
        })
        table = residual_table(edges, test)
        table.insert(0, "Strategy", label.split(":")[0])
        residual.append(table)
    return pd.DataFrame(structure), pd.concat(residual, ignore_index=True)


def selection_text(structure, residual):
    """Plain-language comparison generated from the study tables (numbers only, no model scores)."""
    lines = []
    for _, row in structure.iterrows():
        label = row["Strategy"].split(":")[0]
        lines.append(f"- Strategy {label}: largest group {int(row['Largest group']):,} rows, "
                     f"{int(row['Groups']):,} groups, {int(row['Rows in multi-row groups']):,} rows in multi-row groups.")
    for label in sorted(set(residual["Strategy"])):
        sub = residual[residual["Strategy"] == label]
        at70 = "; ".join(f"{r['measure']}: {r['>= 0.70']}" for _, r in sub.iterrows())
        at60 = "; ".join(f"{r['measure']}: {r['>= 0.60']}" for _, r in sub.iterrows())
        lines.append(f"- Strategy {label}, test rows with a train neighbour >= 0.70 -> {at70}; >= 0.60 -> {at60}.")
    return "\n".join(lines)


def conflict_analysis(df, group_labels):
    """Groups whose members carry different queue and/or priority labels. Labels are never changed."""
    frame = pd.DataFrame({
        "g": group_labels, ID_COLUMN: df[ID_COLUMN].to_numpy(), "queue": df["queue"].to_numpy(),
        "priority": df["priority"].to_numpy(),
        "body_key": df["cleaned_body"].map(normalize_for_exact_match).to_numpy(),
        "text_key": df["cleaned_text"].map(normalize_for_exact_match).to_numpy(),
    })
    nun = frame.groupby("g")[["queue", "priority"]].nunique()
    conflicted = nun[(nun["queue"] > 1) | (nun["priority"] > 1)]
    records = []
    for g, row in conflicted.iterrows():
        members = frame[frame["g"] == g]
        body_labels = members.groupby("body_key")[["queue", "priority"]].nunique()
        exact = bool(((body_labels["queue"] > 1) | (body_labels["priority"] > 1)).any())
        records.append({
            "group": f"G{int(g)}", "rows": int(len(members)),
            "queue_conflict": bool(row["queue"] > 1), "priority_conflict": bool(row["priority"] > 1),
            "identical_text_with_different_labels": exact,
            "ids": ",".join(str(i) for i in sorted(members[ID_COLUMN])[:12]) + ("..." if len(members) > 12 else ""),
        })
    table = pd.DataFrame(records)
    invalid = int((~df["queue"].isin(EXPECTED_QUEUES)).sum() + (~df["priority"].isin(EXPECTED_PRIORITIES)).sum())
    return {
        "table": table, "groups": int(len(table)),
        "rows": int(frame["g"].isin(conflicted.index).sum()),
        "queue_only": int(((nun["queue"] > 1) & (nun["priority"] == 1)).sum()),
        "priority_only": int(((nun["queue"] == 1) & (nun["priority"] > 1)).sum()),
        "both": int(((nun["queue"] > 1) & (nun["priority"] > 1)).sum()),
        "identical_text": int(table["identical_text_with_different_labels"].sum()) if len(table) else 0,
        "invalid_label_rows": invalid,
        "conflict_group_ids": set(int(g) for g in conflicted.index),
    }


def legacy_conflict_groups(df):
    """Re-derive the conflict groups reported by the earlier Stage 4 version
    (binary hashed word 1-2-grams on cleaned_text, cosine >= 0.70) for traceability."""
    vectorizer = HashingVectorizer(n_features=2 ** 20, ngram_range=(1, 2), alternate_sign=False,
                                   binary=True, norm="l2", token_pattern=r"(?u)\b\w+\b")
    matrix = vectorizer.transform(df[TEXT_COLUMN]).tocsr()
    rows, cols, _ = similar_edges(matrix, 0.70)
    n = len(df)
    graph = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return conflict_analysis(df, labels)


# ==================================================
# 7. SPLIT AND OUTPUT VALIDATION
# ==================================================

def distribution_table(splits, column):
    classes = sorted(set().union(*[set(s[column].astype(str)) for s in splits.values()]))
    rows = []
    for cls in classes:
        row = {"class": cls}
        for name, frame in splits.items():
            count = int((frame[column].astype(str) == cls).sum())
            row[f"{name}_n"] = count
            row[f"{name}_pct"] = count / len(frame) * 100
        rows.append(row)
    return pd.DataFrame(rows)


def joint_distribution(splits):
    table = pd.concat([f.groupby(["queue", "priority"]).size().rename(n) for n, f in splits.items()], axis=1)
    table = table.fillna(0).astype(int).reset_index()
    table["total"] = table[list(splits)].sum(axis=1)
    return table


def split_checks(df, splits, group_labels, conflicts):
    checks = []
    ids = {n: set(f[ID_COLUMN]) for n, f in splits.items()}
    total_rows = sum(len(f) for f in splits.values())
    checks.append(make_check("All rows accounted for", total_rows == len(df), f"{total_rows:,} vs {len(df):,}"))
    overlap = len(ids["train"] & ids["test"])
    checks.append(make_check("Train and test are disjoint by source_row_id", overlap == 0, f"{overlap} shared ids"))
    checks.append(make_check("Every input record is in exactly one split",
                             (ids["train"] | ids["test"]) == set(df[ID_COLUMN]) and total_rows == len(df), ""))
    for name, target in SPLIT_TARGETS.items():
        frac = len(splits[name]) / len(df)
        checks.append(make_check(f"{name} size close to {target:.0%}", abs(frac - target) <= SPLIT_TOLERANCE,
                                 f"{len(splits[name]):,} rows = {frac:.2%}"))
    checks.append(make_check("Train and test schemas identical", list(splits['train'].columns) == list(splits['test'].columns),
                             f"{len(splits['train'].columns)} columns"))
    group_of = dict(zip(df[ID_COLUMN], group_labels))
    shared = {group_of[i] for i in ids["train"]} & {group_of[i] for i in ids["test"]}
    checks.append(make_check("No leakage group crosses train/test", not shared, f"{len(shared)} groups cross"))
    keys = {n: set(f[TEXT_COLUMN].map(normalize_for_exact_match)) for n, f in splits.items()}
    checks.append(make_check("No exact duplicate cleaned_text across train/test", not (keys["train"] & keys["test"]),
                             f"{len(keys['train'] & keys['test'])} shared texts"))
    body = {n: set(f["cleaned_body"].map(normalize_for_exact_match)) for n, f in splits.items()}
    checks.append(make_check("No exact duplicate cleaned_body across train/test", not (body["train"] & body["test"]),
                             f"{len(body['train'] & body['test'])} shared bodies"))
    base = df.set_index(ID_COLUMN)[list(TARGET_COLUMNS)]
    for n, f in splits.items():
        got = f.set_index(ID_COLUMN)[list(TARGET_COLUMNS)]
        checks.append(make_check(f"{n}: queue and priority unchanged vs input", got.equals(base.loc[got.index]), ""))
    for column in TARGET_COLUMNS:
        for n, f in splits.items():
            missing = sorted(set(df[column].astype(str)) - set(f[column].astype(str)))
            checks.append(make_check(f"{n}: every {column} class present", not missing,
                                     f"missing: {missing}" if missing else "all classes present"))
    joint_all = set(zip(df["queue"], df["priority"]))
    for n, f in splits.items():
        missing = joint_all - set(zip(f["queue"], f["priority"]))
        checks.append(make_check(f"{n}: every (queue, priority) combination present", not missing,
                                 f"{len(missing)} missing", critical=False))
    test_cells = splits["test"].groupby(["queue", "priority"]).size()
    checks.append(make_check(f"Smallest test (queue, priority) cell >= {SMALL_TEST_CELL}",
                             int(test_cells.min()) >= SMALL_TEST_CELL,
                             f"smallest test cell has {int(test_cells.min())} rows (per-cell metrics will be noisy)",
                             critical=False))
    # conflict groups never split
    split_of = {i: n for n, s in ids.items() for i in s}
    cross_conf = 0
    for g in conflicts["conflict_group_ids"]:
        members = df.loc[group_labels == g, ID_COLUMN]
        if len({split_of[i] for i in members}) > 1:
            cross_conf += 1
    checks.append(make_check("Conflicting-label groups kept together", cross_conf == 0, f"{cross_conf} split across train/test"))
    return checks


def saved_file_checks(written, splits):
    checks = []
    for name, info in written.items():
        path = info["path"]
        try:
            reopened = read_dataset(path)
        except Exception as exc:  # noqa: BLE001
            checks.append(make_check(f"Saved {name}: can be reopened", False, str(exc)))
            continue
        expected = splits[name]
        checks.append(make_check(f"Saved {name}: can be reopened", True, f"{len(reopened):,} rows"))
        checks.append(make_check(f"Saved {name}: row count and columns match",
                                 len(reopened) == len(expected) and list(reopened.columns) == list(expected.columns), ""))
        checks.append(make_check(f"Saved {name}: source_row_id matches",
                                 reopened[ID_COLUMN].tolist() == expected[ID_COLUMN].tolist(), ""))
        same = all(reopened[c].astype(str).tolist() == expected[c].astype(str).tolist()
                   for c in list(TARGET_COLUMNS) + list(STAGE3_TEXT_COLUMNS) + list(NLP_COLUMNS) + list(GROUP_COLUMNS))
        checks.append(make_check(f"Saved {name}: labels, text, NLP and group columns match", same, ""))
        text_cols = list(STAGE3_TEXT_COLUMNS) + list(NLP_COLUMNS)
        nan_free = not any(reopened[c].map(lambda v: not isinstance(v, str)).any() for c in text_cols)
        checks.append(make_check(f"Saved {name}: no NaN in text columns after loading", nan_free, ""))
        limit_ok = (info["serialized_bytes"] <= SIZE_LIMIT_BYTES) == (path.suffix == ".csv")
        checks.append(make_check(f"Saved {name}: 25 MiB format rule respected", limit_ok,
                                 f"serialized {info['serialized_bytes'] / 1048576:.2f} MiB -> {path.name}"))
    both = [s.name for s in (TRAIN_STEM, TEST_STEM)
            if s.with_name(s.name + ".csv").exists() and s.with_name(s.name + ".csv.gz").exists()]
    checks.append(make_check("No dataset exists in both .csv and .csv.gz form", not both, str(both) if both else "none"))
    stale = [relpath(p) for p in LEGACY_VALIDATION_FILES if p.exists()]
    checks.append(make_check("No validation dataset file present", not stale,
                             f"remove old file(s) from the repository: {stale}" if stale else "none", critical=False))
    return checks


# ==================================================
# 8. REPORT
# ==================================================

def df_to_md(frame, float_cols=None, float_fmt="{:.2f}"):
    float_cols = float_cols or []
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "|".join("---" for _ in frame.columns) + "|"]
    for _, row in frame.astype(object).iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            if col in float_cols:
                cells.append(float_fmt.format(value))
            elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                cells.append(f"{int(value):,}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def label_section(info):
    table = info["table"].copy()
    table["count"] = table["count"].astype(int)
    qa = [
        f"- Data type: `{info['dtype']}`; missing: {info['missing']}; empty: {info['empty']}; padded: {info['padded']}",
        f"- Format variants of the same label: {info['inconsistent_formats'] or 'none found'}",
        f"- Unique classes: {info['n_classes']}",
        f"- Majority class: **{info['majority'][0]}** ({info['majority'][1]:,} rows, {info['majority'][2]:.2f}%)",
        f"- Minority class: **{info['minority'][0]}** ({info['minority'][1]:,} rows, {info['minority'][2]:.2f}%)",
        f"- Majority/minority ratio: {info['imbalance_ratio']:.2f}",
        f"- Rare classes (< {RARE_CLASS_FRACTION:.0%} of rows): {', '.join(info['rare']) if info['rare'] else 'none'}",
        "- No class was renamed, merged or removed.",
    ]
    return "\n".join(qa) + "\n\n" + df_to_md(table, ["percent"])


def example_section(nlp, stopwords, frame):
    blocks = []
    for _, row in frame.sort_values(ID_COLUMN).head(3).iterrows():
        text = row[TEXT_COLUMN][:300]
        tokens, lemmas, processed = process_doc(nlp(text), stopwords)
        blocks.append(f"**source_row_id {row[ID_COLUMN]}** (first 300 characters of `cleaned_text`)\n\n"
                      f"- cleaned_text: `{text}`\n- tokens: `{json.dumps(tokens[:25], ensure_ascii=False)} ...`\n"
                      f"- lemmatized_text: `{' '.join(lemmas[:25])} ...`\n- processed_text: `{' '.join(processed[:25])} ...`\n")
    for text, *_ in NLP_EXAMPLES:
        tokens, lemmas, processed = process_doc(nlp(text), stopwords)
        blocks.append(f"- Input: `{text}`\n  - lemmas: `{' '.join(lemmas)}`\n  - processed: `{' '.join(processed)}`")
    return "\n\n".join(blocks)


def build_report(ctx):
    df, splits = ctx["df"], ctx["splits"]
    q_info, p_info = ctx["label_infos"]["queue"], ctx["label_infos"]["priority"]
    joint, conflicts, legacy = ctx["joint"], ctx["conflicts"], ctx["legacy_conflicts"]
    checks = ctx["all_checks"]
    summary = status_summary(checks)
    names = ("train", "test")
    stats = pd.DataFrame({
        "Split": [n.capitalize() for n in names], "Rows": [len(splits[n]) for n in names],
        "Share (%)": [len(splits[n]) / len(df) * 100 for n in names],
        "Target (%)": [SPLIT_TARGETS[n] * 100 for n in names],
        "Groups": [int(splits[n]["group_id"].nunique()) for n in names],
    })
    files = pd.DataFrame([{
        "File": f"`{relpath(ctx['written'][n]['path'])}`", "Format": ctx["written"][n]["format"],
        "Rows": len(splits[n]), "Columns": splits[n].shape[1],
        "UTF-8 size (MiB)": f"{ctx['written'][n]['serialized_bytes'] / 1048576:.2f}",
        "File size (MiB)": f"{size_mib(ctx['written'][n]['path']):.2f}",
        "SHA-256": f"`{ctx['output_sha'][n]}`"} for n in names])
    conflict_rows = conflicts["table"].copy()
    legacy_rows = legacy["table"].copy()
    unresolved = [c for c in checks if c["status"] == WARNING]
    failed = [c for c in checks if c["status"] == FAIL]
    unresolved_text = "\n".join(f"- {c['name']}: {c['detail']}" for c in unresolved) or "- None."
    excluded_rows = "\n".join(f"| `{c}` | {why} |" for c, why in EXCLUDED_FROM_MODEL_INPUTS.items() if c in df.columns
                              or c in GROUP_COLUMNS)
    language_note = ""
    if "language" in df.columns and "predicted_language" in df.columns:
        mismatch = int((df["language"].astype(str) != df["predicted_language"].astype(str)).sum())
        language_note = (f"- The original `language` column disagrees with `predicted_language` in {mismatch:,} rows "
                         f"({mismatch / len(df):.1%}); it is excluded from model inputs.\n")
    protected_rows = (
        f"- Negation: {', '.join(sorted(PROTECTED_NEGATION))}\n"
        f"- Intent and modality: {', '.join(sorted(PROTECTED_INTENT_AND_MODALITY))}\n"
        f"- Urgency and time: {', '.join(sorted(PROTECTED_URGENCY_AND_TIME))}\n"
        f"- Troubleshooting, degree and question words: {', '.join(sorted(PROTECTED_TROUBLESHOOTING))}\n"
        f"- Domain terms added in this version: {', '.join(sorted(PROTECTED_DOMAIN_TERMS))}")
    manifest = json.dumps(ctx["manifest"], indent=2, sort_keys=True)
    final_status = "FAILED" if failed else ("PASSED WITH WARNINGS" if unresolved else "PASSED")

    return f"""# NLP Processing & Dataset Preparation Report (Stage 4)

*Generated automatically by `{SCRIPT_NAME}` on {ctx['started']}. Every number below was computed by that execution.*

## 1. Project and Stage Information

- Project: SmartTicket-NLP. Stage 4: NLP Processing & Dataset Preparation. Contributor: Hadeel.
- Implemented: spaCy tokenization and lemmatization, domain-aware stopword handling, label and conflict analysis, near-duplicate grouping, group-aware stratified 80/20 train/test split, validation and reporting.
- Not implemented (later stages): TF-IDF/CountVectorizer features, feature selection, class balancing, model training and evaluation.

## 2. Input Dataset

| Item | Value |
|---|---|
| Input file | `{relpath(INPUT)}` |
| Rows / columns | {len(df):,} / {ctx['n_input_columns']} |
| Empty `cleaned_subject` rows | {int((df['cleaned_subject'] == '').sum()):,} |
| Empty `cleaned_text` rows | {int((df['cleaned_text'].str.strip() == '').sum()):,} |
| Unique `{ID_COLUMN}` | {df[ID_COLUMN].nunique():,} |
| Loading | `pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)` |
| Input SHA-256 | `{ctx['input_sha']}` |

## 3. Operations Performed (in order)

1. Loaded and validated the Stage 3 file. 2. Inspected labels. 3. Ran spaCy on all rows. 4. Built similarity graphs and compared grouping strategies. 5. Applied the frozen grouping configuration. 6. Split 80/20 with `StratifiedGroupKFold`. 7. Analysed conflicting labels (no label was changed). 8. Validated, wrote, re-read and re-validated the files.

## 4. Input Validation

{checks_table(ctx['input_checks'])}

## 5. Label Distribution

### Queue

{label_section(q_info)}

### Priority

{label_section(p_info)}

### Queue x Priority (all rows)

{df_to_md(joint['crosstab'].reset_index())}

- Cells: {joint['n_cells']}; empty cells: {joint['empty_cells']}; smallest cell: {joint['min_cell']:,} rows; cells with < {RARE_CELL_COUNT} rows: {len(joint['rare_cells'])}.
- Queue imbalance ratio {q_info['imbalance_ratio']:.2f}; priority imbalance ratio {p_info['imbalance_ratio']:.2f}. No balancing, class weights or resampling were applied; this belongs to the modelling stage and must use training data only.

## 6. NLP Processing Methodology

- spaCy `{SPACY_MODEL}` (parser and NER disabled), `nlp.pipe(batch_size={SPACY_BATCH_SIZE})`, applied to `cleaned_text`. spaCy is pretrained and learns nothing from this dataset, so processing all rows before the split cannot leak information.
- `tokens`: JSON array of surface tokens. Placeholders (`<name>`, `<tel_num>`, `<acc_num>`, `<email>`) are merged into single tokens. Whitespace tokens are skipped.
- `lemmatized_text`: spaCy lemma of every token (lower-case); digits/versions/identifiers/placeholders keep their lowercase surface form.
- `processed_text`: lemmas after stopword handling; only `?` and `!` punctuation kept.
- Known weakness: Stage 3 lower-cases the text, which lowers tagger accuracy and can affect some lemmas.

## 7. Tokenization and Lemmatization Results

{ctx['examples']}

- Tokens in `tokens`: {ctx['total_tokens']:,}; tokens kept in `processed_text`: {ctx['kept_tokens']:,}; share removed: {ctx['removal_rate']:.1%}.
- Vocabulary (all rows): {ctx['vocab_lemma']:,} lemma types, {ctx['vocab_processed']:,} in `processed_text`.

## 8. Stopword Corrections

Stopword list = spaCy default list minus protected terms plus `EXTRA_STOPWORDS` (empty). spaCy default: {ctx['n_default_stopwords']} words; {ctx['n_protected_overlap']} are protected; final list {ctx['n_final_stopwords']}.

Protected categories:

{protected_rows}

Corrections relative to the previous version: `serious` (urgency) and the domain terms listed above are now protected. A protected token is kept as its lemma if the lemma is protected (`using`/`used` -> `use`, `n't` -> `not`) and otherwise as its lowercase surface form, so surface form and lemma can no longer disagree. Frequent words are not removed merely for being frequent.

Automated protected-word check on every row: expected and found counts of all protected words are compared exactly (see section 15).

## 9. Conflicting Label Analysis

Labels are never changed, never majority-voted, and conflicting groups are never deleted. A label would be treated as objectively wrong only if it is not one of the {len(EXPECTED_QUEUES)} known queues or 3 known priorities; invalid label rows found: {conflicts['invalid_label_rows']}.

**Final grouping** (selected strategy): {conflicts['groups']:,} groups ({conflicts['rows']:,} rows) contain different labels: queue only {conflicts['queue_only']:,}, priority only {conflicts['priority_only']:,}, both {conflicts['both']:,}. Groups containing exactly identical text with different labels: {conflicts['identical_text']:,}. All conflicting groups are kept inside one split (checked).

**Re-derivation of the earlier 19 groups** (binary hashed word 1-2-grams, cosine >= 0.70): {legacy['groups']:,} groups, {legacy['rows']:,} rows (queue only {legacy['queue_only']}, priority only {legacy['priority_only']}, both {legacy['both']}; identical text with different labels: {legacy['identical_text']}).

{df_to_md(legacy_rows) if len(legacy_rows) else '(none)'}

**Reason for preserving the original queue and priority labels:** This dataset was obtained from an external source, and the team does not have the original annotation guidelines, decision rules, or independently verified ground-truth labels used by its creators. Therefore, the available ticket text and similarity scores are insufficient evidence to determine which queue or priority label is correct when similar tickets have different labels. A disagreement within a similarity group is a signal for documentation, not proof that any individual label is wrong. To avoid introducing unsupported corrections or selection bias, no conflicting labels were changed by manual judgement, majority voting, or automated reassignment; no records were removed solely because of label disagreement. These unresolved inconsistencies are documented as a dataset limitation and may affect model performance and interpretation.

## 10. Near-Duplicate Grouping Methodology

Similarity measures (cosine of L2-normalised TF-IDF vectors, used only to build groups, never saved and never features): `W1_proc` word unigrams on `processed_text`; `W12_clean` word 1-2-grams on `cleaned_text`; `C35_clean` character 3-5-grams (`char_wb`) on `cleaned_text`. Exact duplicates (identical normalised `cleaned_text` or `cleaned_body`) are always merged. A pair is linked if any measure reaches the threshold; groups are connected components.

Strategies compared (text similarity and labels only; no model was trained and no model score was used):

{df_to_md(ctx['study_structure'])}

Residual similarity of the TEST rows to the TRAIN rows under each strategy (count and share of test rows whose most similar train row reaches the threshold):

{df_to_md(ctx['study_residual'])}

**Frozen configuration:** `GROUPING_SPEC = {GROUPING_SPEC}`.

{ctx['selection_text']}

The selected strategy is the one defined in the script; changing it requires re-running the whole script and re-validating. Whether a stricter strategy (for example C) is preferable is a team decision: it removes more residual similarity below 0.70 but creates a very large group.

## 11. Train/Test Split Methodology

- `StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True, random_state={RANDOM_STATE})`, stratified by the joint `(queue, priority)` label, fold {TEST_FOLD} = test (about 20%), the other four folds = train (about 80%).
- Whole groups stay in one split; no valid ticket was removed; no label was changed.
- The split depends only on text similarity, labels and the seed. Test performance was never used.
- For model development use group-aware cross-validation inside the training file with the `group_id` column (for example `StratifiedGroupKFold` on `group_id`). The test file is reserved for the final evaluation.

## 12. Actual Training and Testing Sizes

{df_to_md(stats, ['Share (%)', 'Target (%)'])}

Total: {sum(len(s) for s in splits.values()):,} rows (input {len(df):,}).

## 13. Queue and Priority Distributions

### Queue

{df_to_md(ctx['queue_dist'], [c for c in ctx['queue_dist'].columns if c.endswith('_pct')])}

### Priority

{df_to_md(ctx['prio_dist'], [c for c in ctx['prio_dist'].columns if c.endswith('_pct')])}

### Queue x Priority (counts)

{df_to_md(ctx['joint_table'])}

Rare-class limitation: the smallest test cell has {ctx['min_test_cell']} rows, so per-cell and per-class metrics for the rare classes (for example General Inquiry) are statistically unstable; report macro-F1 together with per-class results.

## 14. Data Leakage Checks

- Exact duplicates and near-duplicate groups never cross train/test (checks in section 15).
- Residual similarity of the final split, grouping measures (zero at or above the grouping threshold by construction; lower thresholds show what remains):

{df_to_md(ctx['final_residual'])}

- The independent similarity measures (not used for grouping) are evaluated by `Preprocessing/Validate_Preprocessing_Hadeel.py`; see `Reports/Validate_Preprocessing_Hadeel.md`.
- **Residual train/test similarity and label disagreements:** High similarity between a training ticket and a testing ticket does not, by itself, establish that either ticket has an incorrect queue or priority label. Because the original dataset annotation criteria and verified ground truth are unavailable, the team did not relabel or delete these tickets based only on similarity. The group-aware split prevents overlap under the selected grouping rules, but independent similarity checks may still flag related tickets. Such cases are reported as a limitation and a potential residual leakage risk, not as confirmed label errors or a guarantee of leakage-free evaluation. The held-out test set is preserved for final evaluation rather than adjusted in response to individual test examples.
- No semantic-similarity guarantee is claimed: paraphrases that share few words, and tickets generated from the same template, can still resemble each other.
- Columns excluded from model inputs (kept only for audit/traceability):

| Column | Reason |
|---|---|
{excluded_rows}

- Recommended text inputs: {', '.join(f'`{c}`' for c in RECOMMENDED_TEXT_COLUMNS)}.
{language_note}
## 15. Automated Validation Results

Totals: {summary[PASS]} PASS, {summary[WARNING]} WARNING, {summary[FAIL]} FAIL.

{checks_table(checks)}

## 16. Output Files

{df_to_md(files)}

Format rule: each dataset is saved as `.csv` when its UTF-8 size is <= {SIZE_LIMIT_BYTES / 1048576:.0f} MiB and as `.csv.gz` otherwise; the rule is applied independently, and only one copy of each dataset exists. Read with `pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)`. Both files have the same {ctx['n_output_columns']} columns: the {ctx['n_input_columns']} Stage 3 columns, `tokens`, `lemmatized_text`, `processed_text`, `group_id`, `label_conflict_group`.

## 17. Execution Environment and Reproducibility Manifest

- Python {platform.python_version()} on {platform.platform()}
- Random seed: {RANDOM_STATE}; folds: {N_FOLDS}; test fold: {TEST_FOLD}

```json
{manifest}
```

## 18. Warnings, Limitations and Final Result

Warnings raised by the checks:

{unresolved_text}

Limitations:

- Grouping depends on the similarity measures and thresholds; it reduces but cannot prove the absence of leakage.
- Stratification is approximate because whole groups move together.
- Lemmatization quality is limited by lower-cased input and the small spaCy model.
- Protected-term lists are a judgement and can be edited at the top of the script.
- Label noise in near-duplicate groups is documented, not corrected.
- Results depend on the installed package versions listed above.
- The test file must be used once, for the final evaluation.

Final status: **{final_status}**
"""


# ==================================================
# 9. MAIN
# ==================================================

def main():
    protected = [Path(str(TRAIN_STEM) + ext) for ext in (".csv", ".csv.gz")] + [Path(str(TEST_STEM) + ext) for ext in (".csv", ".csv.gz")] + [REPORT]
    if any(p.exists() for p in protected):
        raise FileExistsError("Rerun outputs already exist; use a fresh Rerun_Results folder.")
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    if not INPUT.exists():
        raise CriticalValidationError(f"Input file not found: {relpath(INPUT)}")

    print(f"Loading {relpath(INPUT)} ...")
    df = read_dataset(INPUT).reset_index(drop=True)
    n_input_columns = df.shape[1]
    input_sha = sha256_of(INPUT)

    all_checks = []
    input_checks = validate_input(df)
    all_checks.extend(input_checks)

    label_infos = {c: inspect_label(df, c) for c in TARGET_COLUMNS}
    for info in label_infos.values():
        all_checks.extend(label_checks(info, df))
    raise_if_critical_failures(all_checks, "Label inspection")

    joint = joint_label_analysis(df)
    all_checks.append(make_check("Joint (queue, priority) stratification feasible", joint["joint_feasible"],
                                 f"smallest cell = {joint['min_cell']} rows, folds = {N_FOLDS}"))
    raise_if_critical_failures(all_checks, "Joint label analysis")

    print(f"Loading spaCy model {SPACY_MODEL} ...")
    nlp = load_spacy_pipeline()
    stopwords = build_stopword_set(nlp)
    default_stop = {w.lower() for w in nlp.Defaults.stop_words}
    all_checks.extend(nlp_example_checks(nlp, stopwords))

    print(f"Processing all {len(df):,} rows with spaCy ...")
    processed = apply_nlp(df, nlp, stopwords)
    all_checks.extend(nlp_output_checks(df, processed, "all rows"))
    raise_if_critical_failures(all_checks, "NLP validation")

    print("Building similarity graphs ...")
    edges = build_all_edges(processed)
    exact_pairs = exact_duplicate_edges(processed)
    print("Comparing grouping strategies ...")
    study_structure, study_residual = study_strategies(processed, edges, exact_pairs)

    print("Applying the frozen grouping configuration and splitting ...")
    n_groups, group_labels = build_groups(len(processed), edges, GROUPING_SPEC, exact_pairs)
    sizes = np.bincount(group_labels)
    all_checks.append(make_check(f"Largest group <= {MAX_GROUP_FRACTION:.0%} of rows",
                                 sizes.max() <= MAX_GROUP_FRACTION * len(processed),
                                 f"largest group {int(sizes.max())} rows; {int(n_groups):,} groups", critical=False))
    test_mask = stratified_group_split(processed, group_labels)

    processed["group_id"] = (pd.Series(processed[ID_COLUMN].to_numpy()).groupby(group_labels).transform("min")
                             .to_numpy())
    conflicts = conflict_analysis(processed, group_labels)
    processed["label_conflict_group"] = [int(g) in conflicts["conflict_group_ids"] for g in group_labels]
    print("Re-deriving the earlier conflict groups ...")
    legacy = legacy_conflict_groups(processed)

    all_checks.append(make_check("Invalid label values", conflicts["invalid_label_rows"] == 0,
                                 f"{conflicts['invalid_label_rows']} rows"))
    all_checks.append(make_check("Conflicting-label groups (informational, labels preserved)", True,
                                 f"{conflicts['groups']:,} groups, {conflicts['rows']:,} rows"))

    expected_columns = list(df.columns) + list(NLP_COLUMNS) + list(GROUP_COLUMNS)
    processed = processed[expected_columns]
    splits = {"train": processed.loc[~test_mask].copy(), "test": processed.loc[test_mask].copy()}
    all_checks.extend(split_checks(df, splits, group_labels, conflicts))
    final_residual = residual_table(edges, test_mask)
    grouping_measure_residual = 0
    for name, threshold in GROUPING_SPEC:
        best = residual_counts(edges[name], test_mask)
        grouping_measure_residual += int((best >= threshold).sum())
    all_checks.append(make_check("No test row reaches a grouping threshold against train (grouping measures)",
                                 grouping_measure_residual == 0, f"{grouping_measure_residual} rows"))
    raise_if_critical_failures(all_checks, "Split validation")

    for name in splits:
        all_checks.extend(nlp_output_checks(df.loc[splits[name].index], splits[name][list(df.columns) + list(NLP_COLUMNS)],
                                            name))
    raise_if_critical_failures(all_checks, "NLP validation per split")

    written = {}
    for name, stem in (("train", TRAIN_STEM), ("test", TEST_STEM)):
        print(f"Writing {name} ({len(splits[name]):,} rows) ...")
        written[name] = write_dataset(splits[name], stem)
    all_checks.extend(saved_file_checks(written, splits))
    raise_if_critical_failures(all_checks, "Saved file validation")

    versions = package_versions()
    try:
        import spacy
        versions["spacy"] = spacy.__version__
    except ImportError:
        pass
    output_sha = {n: sha256_of(i["path"]) for n, i in written.items()}
    tokens_total = int(sum(len(json.loads(v)) for v in processed["tokens"]))
    kept_total = int(processed["processed_text"].str.split().str.len().sum())
    manifest = {
        "script": SCRIPT_NAME, "python": platform.python_version(), "packages": versions,
        "random_state": RANDOM_STATE, "n_folds": N_FOLDS, "test_fold": TEST_FOLD,
        "grouping_spec": [list(item) for item in GROUPING_SPEC],
        "min_edge_similarity": MIN_EDGE_SIMILARITY, "spacy_model": SPACY_MODEL,
        "size_limit_bytes": SIZE_LIMIT_BYTES,
        "input": {"file": relpath(INPUT), "rows": len(df), "sha256": input_sha},
        "outputs": {n: {"file": relpath(i["path"]), "rows": len(splits[n]), "columns": splits[n].shape[1],
                        "file_bytes": i["file_bytes"], "sha256": output_sha[n]} for n, i in written.items()},
    }
    lemma_vocab = Counter(w for t in processed["lemmatized_text"] for w in t.split())
    proc_vocab = Counter(w for t in processed["processed_text"] for w in t.split())
    test_cells = splits["test"].groupby(["queue", "priority"]).size()
    ctx = {
        "df": df, "splits": splits, "label_infos": label_infos, "joint": joint, "conflicts": conflicts,
        "legacy_conflicts": legacy, "all_checks": all_checks, "input_checks": input_checks, "written": written,
        "output_sha": output_sha, "input_sha": input_sha, "n_input_columns": n_input_columns,
        "n_output_columns": len(expected_columns), "manifest": manifest, "started": started,
        "examples": example_section(nlp, stopwords, processed),
        "n_default_stopwords": len(default_stop),
        "n_protected_overlap": len(default_stop & {p.lower() for p in PROTECTED_TERMS}),
        "n_final_stopwords": len(stopwords), "total_tokens": tokens_total, "kept_tokens": kept_total,
        "removal_rate": 1 - kept_total / max(tokens_total, 1),
        "vocab_lemma": len(lemma_vocab), "vocab_processed": len(proc_vocab),
        "study_structure": study_structure, "study_residual": study_residual, "final_residual": final_residual,
        "selection_text": selection_text(study_structure, study_residual),
        "queue_dist": distribution_table(splits, "queue"), "prio_dist": distribution_table(splits, "priority"),
        "joint_table": joint_distribution(splits), "min_test_cell": int(test_cells.min()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(build_report(ctx), encoding="utf-8")

    summary = status_summary(all_checks)
    print(f"Done. PASS={summary[PASS]} WARNING={summary[WARNING]} FAIL={summary[FAIL]}")
    for name, info in written.items():
        print(f"  {name}: {relpath(info['path'])} ({info['file_bytes'] / 1048576:.2f} MiB)")
    print(f"Report: {relpath(REPORT)}")


if __name__ == "__main__":
    try:
        main()
    except CriticalValidationError as error:
        print(f"CRITICAL: {error}", file=sys.stderr)
        sys.exit(1)
