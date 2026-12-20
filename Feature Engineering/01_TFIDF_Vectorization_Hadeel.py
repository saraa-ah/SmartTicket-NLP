"""SmartTicket-NLP | Task 1: TF-IDF vectorization (Hadeel).

Run: python "Feature Engineering/TFIDF_Vectorization_Hadeel.py"
Reads the FINAL corrected train and model-ready test datasets.
Fits vocabulary/IDF on training data only; does not alter input CSVs.
"""

from datetime import datetime
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "Rerun_Results" / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz"
TEST_PATH = ROOT / "Rerun_Results" / "Data" / "Processed" / "test_Hadeel_model_ready.csv"
OUT_DIR = ROOT / "Rerun_Results" / "Features" / "Hadeel"
REPORT_PATH = ROOT / "Rerun_Results" / "Reports" / "Feature_Engineering" / "TFIDF_Vectorization_Hadeel_Report.md"
TEXT_COL = "processed_text"
ID_COL = "source_row_id"
GROUP_COL = "group_id"
LABEL_COLS = ("queue", "priority")
BASE_PARAMS = dict(
    lowercase=False,
    token_pattern=r"\S+",
    stop_words=None,
    min_df=2,
    max_df=0.95,
    max_features=None,
    sublinear_tf=True,
    norm="l2",
    use_idf=True,
    smooth_idf=True,
    dtype=np.float32,
)
CONFIGS = {
    "unigram": ("Unigrams", (1, 1)),
    "bigram": ("Unigrams + Bigrams", (1, 2)),
}


class ValidationError(RuntimeError):
    pass


class CheckLog:
    def __init__(self):
        self.rows = []

    def check(self, scope, name, condition, detail=""):
        passed = bool(condition)
        self.rows.append((scope, name, "PASS" if passed else "FAIL", str(detail)))
        print(f"  [{'PASS' if passed else 'FAIL'}] {scope}: {name}")
        if not passed:
            raise ValidationError(f"{scope}: {name}. {detail}")


def load_data():
    for path in (TRAIN_PATH, TEST_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Input file missing: {path}")
    return pd.read_csv(TRAIN_PATH, compression="gzip"), pd.read_csv(TEST_PATH)


def inspect_dataset(df):
    text = df[TEXT_COL] if TEXT_COL in df else pd.Series(dtype="object")
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "missing_text": int(text.isna().sum()),
        "empty_text": int(text.fillna("").astype(str).str.strip().eq("").sum()),
        "duplicate_ids": int(df[ID_COL].duplicated().sum()) if ID_COL in df else None,
        "groups": int(df[GROUP_COL].nunique()) if GROUP_COL in df else None,
        "label_missing": {c: int(df[c].isna().sum()) for c in LABEL_COLS if c in df},
        "language_counts": df["language"].value_counts().to_dict() if "language" in df else {},
        "conflict_rows": int(df["label_conflict_group"].fillna(False).astype(str).str.lower().eq("true").sum())
        if "label_conflict_group" in df else 0,
    }


def validate_datasets(train, test, log):
    for split, df in (("train", train), ("test", test)):
        log.check("Dataset", f"{split} has required columns",
                  {TEXT_COL, ID_COL, GROUP_COL, *LABEL_COLS}.issubset(df.columns))
        log.check("Dataset", f"{split} is not empty", len(df) > 0)
        log.check("Dataset", f"{split} text is non-null", df[TEXT_COL].notna().all())
        log.check("Dataset", f"{split} text is nonempty", df[TEXT_COL].fillna("").astype(str).str.strip().ne("").all())
        log.check("Dataset", f"{split} text contains strings", df[TEXT_COL].map(lambda x: isinstance(x, str)).all())
        log.check("Dataset", f"{split} source IDs are present and unique",
                  df[ID_COL].notna().all() and df[ID_COL].is_unique)
        log.check("Dataset", f"{split} groups are present", df[GROUP_COL].notna().all())
        for label in LABEL_COLS:
            log.check("Dataset", f"{split} has no missing {label}", df[label].notna().all())
    # The leaked ticket was already removed upstream; verify, never delete here.
    log.check("Dataset", "previously leaked ticket 9697 absent from final test",
              not test[ID_COL].astype(str).eq("9697").any())
    log.check("Dataset", "train and test source IDs do not overlap",
              set(train[ID_COL]).isdisjoint(set(test[ID_COL])))
    log.check("Dataset", "train and test groups do not overlap",
              set(train[GROUP_COL]).isdisjoint(set(test[GROUP_COL])))

    for label in LABEL_COLS:
        unseen = sorted(set(test[label]) - set(train[label]))
        log.check(
            "Dataset",
            f"every test {label} class also appears in train",
            not unseen,
            f"unseen classes: {unseen}" if unseen else ""
        )

    shared_texts = set(train[TEXT_COL]) & set(test[TEXT_COL])
    log.check(
        "Dataset",
        "no identical processed_text appears in both train and test",
        not shared_texts,
        f"{len(shared_texts)} shared texts" if shared_texts else ""
    )


def output_paths(key):
    return {
        "train": OUT_DIR / f"tfidf_{key}_train.npz",
        "test": OUT_DIR / f"tfidf_{key}_test.npz",
        "vectorizer": OUT_DIR / f"{key}_vectorizer.joblib",
    }


def build_and_validate(key, train_text, test_text, log):
    title, ngram_range = CONFIGS[key]
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, **BASE_PARAMS)
    start = time.perf_counter()
    x_train = vectorizer.fit_transform(train_text).tocsr()
    x_test = vectorizer.transform(test_text).tocsr()
    elapsed = time.perf_counter() - start
    terms = vectorizer.get_feature_names_out()
    for split, x, expected_rows in (("train", x_train, len(train_text)), ("test", x_test, len(test_text))):
        log.check(title, f"{split} matrix has correct row count", x.shape[0] == expected_rows)
        log.check(title, f"{split} matrix is sparse CSR", sparse.isspmatrix_csr(x))
        log.check(title, f"{split} matrix has only finite values", np.isfinite(x.data).all())
        log.check(title, f"{split} matrix has nonnegative weights", (x.data >= 0).all())
        log.check(title, f"{split} matrix is float32", x.dtype == np.float32)
    log.check(title, "train/test have identical feature dimensions", x_train.shape[1] == x_test.shape[1])
    log.check(title, "feature count matches vocabulary", len(terms) == x_train.shape[1] == len(vectorizer.vocabulary_))
    log.check(title, "vocabulary indices align with feature names",
              all(vectorizer.vocabulary_[term] == i for i, term in enumerate(terms)))
    log.check(title, "each feature occurs in at least 2 training tickets",
              (x_train.getnnz(axis=0) >= BASE_PARAMS["min_df"]).all())
    log.check(title, "vocabulary was fitted from training text", not vectorizer.fixed_vocabulary_)
    n_bigram = sum(" " in term for term in terms)
    return vectorizer, x_train, x_test, {
        "title": title,
        "train_shape": x_train.shape,
        "test_shape": x_test.shape,
        "features": len(terms),
        "unigrams": len(terms) - n_bigram,
        "bigrams": n_bigram,
        "nnz_train": x_train.nnz,
        "nnz_test": x_test.nnz,
        "sparsity_train": 100 * (1 - x_train.nnz / (x_train.shape[0] * x_train.shape[1])),
        "sparsity_test": 100 * (1 - x_test.nnz / (x_test.shape[0] * x_test.shape[1])),
        "time_sec": elapsed,
        "train_mb": (x_train.data.nbytes + x_train.indices.nbytes + x_train.indptr.nbytes) / 1024**2,
        "test_mb": (x_test.data.nbytes + x_test.indices.nbytes + x_test.indptr.nbytes) / 1024**2,
        "common_terms": [str(x) for x in terms[np.argsort(vectorizer.idf_)[:5]]],
    }


def save_and_verify(key, vectorizer, x_train, x_test, sample_text, log):
    paths = output_paths(key)
    sparse.save_npz(paths["train"], x_train)
    sparse.save_npz(paths["test"], x_test)
    joblib.dump(vectorizer, paths["vectorizer"])
    for path in paths.values():
        log.check("Saved files", f"{path.name} exists and is nonempty", path.is_file() and path.stat().st_size > 0)
    for split, original in (("train", x_train), ("test", x_test)):
        loaded = sparse.load_npz(paths[split])
        log.check("Saved files", f"{key} {split} matrix shape preserved", loaded.shape == original.shape)
        log.check("Saved files", f"{key} {split} matrix values preserved", (loaded != original).nnz == 0)
    reloaded = joblib.load(paths["vectorizer"])
    log.check("Saved files", f"{key} vectorizer vocabulary preserved",
              reloaded.vocabulary_ == vectorizer.vocabulary_)
    log.check("Saved files", f"{key} vectorizer produces same transform",
              (reloaded.transform([sample_text]) != vectorizer.transform([sample_text])).nnz == 0)


def write_report(train, test, train_info, test_info, stats, log):
    rel = lambda p: p.relative_to(ROOT).as_posix()

    def english_share(df):
        if {"language", "predicted_language"} <= set(df.columns):
            de = df[df["language"] == "de"]
            return len(de), int((de["predicted_language"] == "en").sum())
        return 0, 0

    (de_train, en_train), (de_test, en_test) = (
        english_share(train),
        english_share(test),
    )

    lines = [
        "# SmartTicket-NLP - Task 1: TF-IDF Vectorization Report", "",
        "## Project information", "",
        f"- Task owner: Hadeel",
        f"- Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- Python: {sys.version.split()[0]}; scikit-learn: {sklearn.__version__}; scipy: {scipy.__version__}; numpy: {np.__version__}; pandas: {pd.__version__}",
        f"- Train input: `{rel(TRAIN_PATH)}`",
        f"- Test input: `{rel(TEST_PATH)}`", "",
        "## Objective and methodology", "",
        "Convert the `processed_text` column to sparse TF-IDF representations using (1,1) unigrams and (1,2) unigrams + bigrams.",
        "Each vectorizer learns its vocabulary and IDF weights from training text only. The held-out test data is transformed without refitting.",
        "No target labels, answer text, or metadata are used as TF-IDF features. No feature selection or model fitting is performed here.", "",
        "## Dataset overview", "",
        "| Metric | Train | Test |", "|---|---:|---:|",
        f"| Rows | {len(train)} | {len(test)} |",
        f"| Columns | {len(train.columns)} | {len(test.columns)} |",
        f"| Missing processed text | {train_info['missing_text']} | {test_info['missing_text']} |",
        f"| Empty processed text | {train_info['empty_text']} | {test_info['empty_text']} |",
        f"| Duplicate source IDs | {train_info['duplicate_ids']} | {test_info['duplicate_ids']} |",
        f"| Unique groups | {train_info['groups']} | {test_info['groups']} |",
        f"| Flagged conflicting-label rows | {train_info['conflict_rows']} | {test_info['conflict_rows']} |", "",
        "## TF-IDF settings", "",
        "| Parameter | Value |", "|---|---|",
    ]
    for name, value in BASE_PARAMS.items():
        lines.append(f"| `{name}` | `{value}` |")
    lines.extend(["", "## Results", "", "| Metric | Unigrams | Unigrams + Bigrams |", "|---|---:|---:|"])
    u, b = stats["unigram"], stats["bigram"]
    for label, field in (("Train matrix shape", "train_shape"), ("Test matrix shape", "test_shape"),
                         ("Total features", "features"), ("Unigrams", "unigrams"), ("Bigrams", "bigrams"),
                         ("Train nonzero elements", "nnz_train"), ("Test nonzero elements", "nnz_test"),
                         ("Train sparsity (%)", "sparsity_train"), ("Test sparsity (%)", "sparsity_test"),
                         ("Time (seconds)", "time_sec"), ("Train sparse memory (MB)", "train_mb"),
                         ("Test sparse memory (MB)", "test_mb")):
        lines.append(f"| {label} | {u[field]} | {b[field]} |")
    lines.extend(["", "## Validation", "", "| Scope | Check | Status | Detail |", "|---|---|---|---|"])
    for scope, name, status, detail in log.rows:
        lines.append(f"| {scope} | {name} | {status} | {detail.replace('|', '/')} |")
    lines.extend(["", f"**{sum(r[2] == 'PASS' for r in log.rows)} / {len(log.rows)} checks passed.**", "",
                  "## Outputs", "", "| File | Purpose |", "|---|---|"])
    for key in CONFIGS:
        paths = output_paths(key)
        for kind, path in paths.items():
            lines.append(f"| `{rel(path)}` | {CONFIGS[key][0]} {kind} |")
    lines.extend(["", "## Limitations and next steps", "",
                  f"- The `language` column is unreliable: {de_train} training and {de_test} test rows are labelled `de`, but "
                  f"{en_train} and {en_test} of them have `predicted_language` = `en`. Their `processed_text` is English. The column is not used as a feature.",
                  "- The whitespace token pattern retains punctuation and technical terms; feature selection may reduce low-value features.",
                  "- Test-only terms and terms appearing in fewer than two training tickets are excluded from the learned vocabulary.",
                  "- For cross-validation, fit feature selection and any TF-IDF tuning within each training fold and use group-aware splits by `group_id`.",
                  "- Do not use the held-out test set to choose features, hyperparameters, or the winning model.", ""])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    train, test = load_data()
    log = CheckLog()
    train_info, test_info = inspect_dataset(train), inspect_dataset(test)
    print(f"Training: {len(train)} rows; final test: {len(test)} rows")
    validate_datasets(train, test, log)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats, vecs = {}, {}
    for key in CONFIGS:
        print(f"\nBuilding {CONFIGS[key][0]}...")
        vec, x_train, x_test, stats[key] = build_and_validate(key, train[TEXT_COL], test[TEXT_COL], log)
        vecs[key] = vec
        save_and_verify(key, vec, x_train, x_test, train[TEXT_COL].iloc[0], log)
        print(f"  train: {x_train.shape}; test: {x_test.shape}")
    uni = set(vecs["unigram"].get_feature_names_out())
    bi = set(vecs["bigram"].get_feature_names_out())
    log.check("Vocabulary", "unigram vocabulary contains no bigrams", all(" " not in t for t in uni))
    log.check("Vocabulary", "bigram vocabulary includes bigrams", any(" " in t for t in bi))
    log.check("Vocabulary", "all unigram features appear in combined vocabulary", uni <= bi)
    write_report(train, test, train_info, test_info, stats, log)
    print(f"\nAll {len(log.rows)} checks passed. Report: {REPORT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except (ValidationError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
