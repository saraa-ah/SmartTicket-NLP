"""
SmartTicket-NLP | Task 4: Feature Scaling, Integration & Verification

Run from the project root or this file's folder:
    python "Feature Engineering/04_Feature_Integration.py"

This script:
- validates Task 1 and Task 3 artifacts without modifying them;
- independently reproduces Task 2's four configurations using fold-local TF-IDF
  and Chi-square selection (training data only);
- analyzes and scales the five numerical features using training statistics;
- integrates numeric features with the saved Task 1 sparse TF-IDF matrices;
- saves only the deliverables specified for Task 4.

Original datasets and previous-task artifacts are read-only.
"""

from __future__ import annotations

from datetime import datetime
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

# Shared selector module keeps saved Task 5 pipelines loadable.
from feature_transformers import DataFrameColumnSelector


# ---------------------------------------------------------------------------
# 1. Paths and fixed settings
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent

TRAIN_PATH = ROOT / "Rerun_Results" / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz"
TEST_PATH = ROOT / "Rerun_Results" / "Data" / "Processed" / "test_Hadeel_model_ready.csv"

OWNER_DIR = ROOT / "Rerun_Results" / "Features" / "Remas"
HADEEL_DIR = ROOT / "Rerun_Results" / "Features" / "Hadeel"
REPORT_PATH = ROOT / "Rerun_Results" / "Reports" / "Feature_Engineering" / "04_Feature_Integration_Report.md"

TRAIN_EXTRA_PATH = OWNER_DIR / "extra_features_train.csv"
TEST_EXTRA_PATH = OWNER_DIR / "extra_features_test.csv"

TASK2_DIR_CANDIDATES = [
    ROOT / "Rerun_Results" / "Features" / "Task2_FeatureSelection",
    ROOT / "Rerun_Results" / "Features" / "Remas" / "Task2_FeatureSelection",
    ROOT / "Rerun_Results" / "Features" / "Hadeel" / "Task2_FeatureSelection",
]

EXPECTED_TRAIN_ROWS = 15497
EXPECTED_TEST_ROWS = 3873
EXPECTED_UNIGRAM_FEATURES = 3059
EXPECTED_BIGRAM_FEATURES = 47713

TEXT_COL = "processed_text"
ID_COL = "source_row_id"
GROUP_COL = "group_id"
TARGETS = ("queue", "priority")

NUMERIC_FEATURES = [
    "word_count",
    "char_count",
    "subject_length",
    "body_length",
    "has_subject",
]

TFIDF_BASE_PARAMS = dict(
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

CV_PARAMS = dict(n_splits=3, shuffle=True, random_state=42)
CLASSIFIER_PARAMS = dict(
    loss="hinge",
    alpha=1e-4,
    max_iter=1000,
    tol=1e-3,
    random_state=42,
)

CONFIGS = [
    {
        "config_id": "unigram_no_fs",
        "label": "Unigrams without Feature Selection",
        "ngram_range": (1, 1),
        "feature_selection": None,
        "k": None,
    },
    {
        "config_id": "bigram_no_fs",
        "label": "Unigrams + Bigrams without Feature Selection",
        "ngram_range": (1, 2),
        "feature_selection": None,
        "k": None,
    },
    {
        "config_id": "bigram_chi2_3000",
        "label": "Unigrams + Bigrams with SelectKBest(chi2, k=3000)",
        "ngram_range": (1, 2),
        "feature_selection": "chi2",
        "k": 3000,
    },
    {
        "config_id": "bigram_chi2_10000",
        "label": "Unigrams + Bigrams with SelectKBest(chi2, k=10000)",
        "ngram_range": (1, 2),
        "feature_selection": "chi2",
        "k": 10000,
    },
]


# ---------------------------------------------------------------------------
# 2. Logging and utility functions
# ---------------------------------------------------------------------------

class ValidationError(RuntimeError):
    pass


class CheckLog:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def check(self, scope: str, name: str, condition: bool, detail: str = "") -> bool:
        passed = bool(condition)
        status = "PASS" if passed else "FAIL"
        self.rows.append(
            {"scope": scope, "check": name, "status": status, "detail": str(detail)}
        )
        print(f"[{status}] {scope}: {name}" + (f" — {detail}" if detail else ""))
        return passed

    def require(self, scope: str, name: str, condition: bool, detail: str = "") -> None:
        if not self.check(scope, name, condition, detail):
            raise ValidationError(f"{scope}: {name}. {detail}")


def find_task2_dir() -> Path:
    for folder in TASK2_DIR_CANDIDATES:
        if (folder / "cv_summary.csv").is_file():
            return folder
    tried = "\n".join(str(p) for p in TASK2_DIR_CANDIDATES)
    raise FileNotFoundError(
        "Could not find Task 2 cv_summary.csv. Checked:\n" + tried
    )


def matrix_close(a, b, atol: float = 1e-6) -> bool:
    if a.shape != b.shape:
        return False
    diff = (a - b).tocsr()
    if diff.nnz == 0:
        return True
    return bool(np.max(np.abs(diff.data)) <= atol)


def sparse_mb(matrix) -> float:
    matrix = matrix.tocsr()
    return float(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    ) / (1024 ** 2)


def dataframe_markdown(df: pd.DataFrame, index: bool = False) -> str:
    """Render a small DataFrame as Markdown without requiring tabulate."""
    if df.empty:
        return "_No rows available._"
    view = df.copy()
    if index:
        view.insert(0, "index", view.index.astype(str))
    headers = [str(column) for column in view.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in view.itertuples(index=False, name=None):
        values = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)


# ---------------------------------------------------------------------------
# 3. Load datasets and validate IDs / source data
# ---------------------------------------------------------------------------

def load_inputs():
    for path in (TRAIN_PATH, TEST_PATH, TRAIN_EXTRA_PATH, TEST_EXTRA_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    train = pd.read_csv(TRAIN_PATH, compression="gzip")
    test = pd.read_csv(TEST_PATH)
    train_extra = pd.read_csv(TRAIN_EXTRA_PATH)
    test_extra = pd.read_csv(TEST_EXTRA_PATH)

    task2_dir = find_task2_dir()
    task2_summary_path = task2_dir / "cv_summary.csv"
    task2_folds_path = task2_dir / "cv_fold_results.csv"
    task2_config_path = task2_dir / "experiment_config.json"

    if not task2_folds_path.is_file():
        raise FileNotFoundError(f"Task 2 fold results not found: {task2_folds_path}")
    if not task2_config_path.is_file():
        raise FileNotFoundError(f"Task 2 experiment config not found: {task2_config_path}")

    task2_summary = pd.read_csv(task2_summary_path)
    task2_old_folds = pd.read_csv(task2_folds_path)
    task2_config = json.loads(task2_config_path.read_text(encoding="utf-8"))

    return (
        train, test, train_extra, test_extra,
        task2_dir, task2_summary, task2_old_folds, task2_config,
    )


def validate_source_datasets(train: pd.DataFrame, test: pd.DataFrame, log: CheckLog):
    required = {TEXT_COL, ID_COL, GROUP_COL, *TARGETS}
    for split, df, expected in (
        ("Training", train, EXPECTED_TRAIN_ROWS),
        ("Testing", test, EXPECTED_TEST_ROWS),
    ):
        log.require("Input", f"{split}: required columns present",
                    required.issubset(df.columns),
                    f"missing={sorted(required - set(df.columns))}")
        log.require("Input", f"{split}: expected row count",
                    len(df) == expected, f"actual={len(df)}, expected={expected}")
        log.require("Input", f"{split}: source_row_id present and unique",
                    df[ID_COL].notna().all() and df[ID_COL].is_unique,
                    f"unique IDs={df[ID_COL].nunique()}")
        log.require("Input", f"{split}: group_id has no missing values",
                    df[GROUP_COL].notna().all())
        log.require("Input", f"{split}: processed_text has no missing values",
                    df[TEXT_COL].notna().all())
        log.require("Input", f"{split}: processed_text has no empty values",
                    df[TEXT_COL].astype(str).str.strip().ne("").all())
        for target in TARGETS:
            log.require("Input", f"{split}: {target} has no missing labels",
                        df[target].notna().all())

    train_ids = set(train[ID_COL].astype(str))
    test_ids = set(test[ID_COL].astype(str))
    train_groups = set(train[GROUP_COL].astype(str))
    test_groups = set(test[GROUP_COL].astype(str))

    log.require("Input", "No duplicate training source_row_id",
                train[ID_COL].is_unique)
    log.require("Input", "No duplicate testing source_row_id",
                test[ID_COL].is_unique)
    log.require("Input", "Train/test source_row_id do not overlap",
                train_ids.isdisjoint(test_ids),
                f"overlap={len(train_ids.intersection(test_ids))}")
    log.require("Input", "Train/test group_id do not overlap",
                train_groups.isdisjoint(test_groups),
                f"overlap={len(train_groups.intersection(test_groups))}")
    log.require("Input", "Ticket 9697 is absent from final test",
                "9697" not in test_ids)


# ---------------------------------------------------------------------------
# 4. Verify Task 1 TF-IDF artifacts against their saved vectorizers
# ---------------------------------------------------------------------------

def verify_task1(train, test, log: CheckLog):
    artifacts = {}
    specs = {
        "unigram": {
            "vectorizer": HADEEL_DIR / "unigram_vectorizer.joblib",
            "train": HADEEL_DIR / "tfidf_unigram_train.npz",
            "test": HADEEL_DIR / "tfidf_unigram_test.npz",
            "expected": EXPECTED_UNIGRAM_FEATURES,
        },
        "bigram": {
            "vectorizer": HADEEL_DIR / "bigram_vectorizer.joblib",
            "train": HADEEL_DIR / "tfidf_bigram_train.npz",
            "test": HADEEL_DIR / "tfidf_bigram_test.npz",
            "expected": EXPECTED_BIGRAM_FEATURES,
        },
    }

    for key, paths in specs.items():
        for kind in ("vectorizer", "train", "test"):
            log.require("Task 1", f"{key}: {kind} artifact exists",
                        paths[kind].is_file(), str(paths[kind]))

        vectorizer = joblib.load(paths["vectorizer"])
        x_train_saved = sparse.load_npz(paths["train"]).tocsr()
        x_test_saved = sparse.load_npz(paths["test"]).tocsr()

        x_train_rebuilt = vectorizer.transform(train[TEXT_COL].astype(str)).tocsr()
        x_test_rebuilt = vectorizer.transform(test[TEXT_COL].astype(str)).tocsr()

        log.check("Task 1", f"{key}: vocabulary feature count matches expected",
                  len(vectorizer.vocabulary_) == paths["expected"],
                  f"actual={len(vectorizer.vocabulary_)}, expected={paths['expected']}")
        log.require("Task 1", f"{key}: train matrix has correct rows",
                    x_train_saved.shape[0] == len(train),
                    f"shape={x_train_saved.shape}")
        log.require("Task 1", f"{key}: test matrix has correct rows",
                    x_test_saved.shape[0] == len(test),
                    f"shape={x_test_saved.shape}")
        log.require("Task 1", f"{key}: train/test feature dimensions match",
                    x_train_saved.shape[1] == x_test_saved.shape[1])
        log.require("Task 1", f"{key}: train matrix is CSR",
                    sparse.isspmatrix_csr(x_train_saved))
        log.require("Task 1", f"{key}: test matrix is CSR",
                    sparse.isspmatrix_csr(x_test_saved))
        log.require("Task 1", f"{key}: saved train matrix matches saved vectorizer",
                    matrix_close(x_train_saved, x_train_rebuilt))
        log.require("Task 1", f"{key}: saved test matrix matches saved vectorizer",
                    matrix_close(x_test_saved, x_test_rebuilt))
        log.require("Task 1", f"{key}: matrices contain finite values",
                    np.isfinite(x_train_saved.data).all()
                    and np.isfinite(x_test_saved.data).all())
        log.require("Task 1", f"{key}: matrices contain no negative TF-IDF values",
                    (x_train_saved.data >= 0).all()
                    and (x_test_saved.data >= 0).all())

        artifacts[key] = {
            "vectorizer": vectorizer,
            "train": x_train_saved,
            "test": x_test_saved,
            "vocabulary_size": len(vectorizer.vocabulary_),
            "train_nnz": int(x_train_saved.nnz),
            "test_nnz": int(x_test_saved.nnz),
            "train_sparse_mb": sparse_mb(x_train_saved),
            "test_sparse_mb": sparse_mb(x_test_saved),
        }

    return artifacts


# ---------------------------------------------------------------------------
# 5. Verify Task 3 numeric features and row alignment
# ---------------------------------------------------------------------------

def clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str)


def recompute_task3_features(df: pd.DataFrame, other_split: pd.DataFrame) -> pd.DataFrame:
    if TEXT_COL in df.columns and TEXT_COL in other_split.columns:
        text = clean_text(df[TEXT_COL])
    else:
        text = (
            clean_text(df["subject"]).str.strip()
            + " "
            + clean_text(df["body"]).str.strip()
        ).str.strip()

    subject = clean_text(df["subject"]).str.strip()
    body = clean_text(df["body"]).str.strip()

    return pd.DataFrame({
        "word_count": text.apply(lambda value: len(value.split())),
        "char_count": text.apply(len),
        "subject_length": subject.apply(len),
        "body_length": body.apply(len),
        "has_subject": subject.apply(lambda value: 1 if value else 0),
    })


def verify_task3_features(
    train, test, train_extra, test_extra, log: CheckLog
):
    aligned = {}
    for split, source, extra, other in (
        ("Training", train, train_extra, test),
        ("Testing", test, test_extra, train),
    ):
        log.require("Task 3", f"{split}: feature row count matches source",
                    len(source) == len(extra),
                    f"source={len(source)}, features={len(extra)}")
        log.require("Task 3", f"{split}: all five numeric features exist",
                    set(NUMERIC_FEATURES).issubset(extra.columns),
                    f"missing={sorted(set(NUMERIC_FEATURES) - set(extra.columns))}")
        log.require("Task 3", f"{split}: source_row_id is preserved",
                    ID_COL in extra.columns
                    and source[ID_COL].astype(str).equals(extra[ID_COL].astype(str)))
        log.require("Task 3", f"{split}: group_id is preserved",
                    GROUP_COL in extra.columns
                    and source[GROUP_COL].astype(str).equals(extra[GROUP_COL].astype(str)))

        expected = recompute_task3_features(source, other)
        actual = extra[NUMERIC_FEATURES].copy()
        for col in NUMERIC_FEATURES:
            actual[col] = pd.to_numeric(actual[col], errors="coerce")

        log.require("Task 3", f"{split}: no missing numeric values",
                    actual.notna().all().all())
        log.require("Task 3", f"{split}: numeric values are finite",
                    np.isfinite(actual.to_numpy(dtype=float)).all())
        log.require("Task 3", f"{split}: no negative numeric values",
                    (actual.to_numpy(dtype=float) >= 0).all())
        log.require("Task 3", f"{split}: has_subject is binary",
                    actual["has_subject"].isin([0, 1]).all())
        log.require("Task 3", f"{split}: saved features match Task 3 definitions",
                    np.allclose(
                        actual.to_numpy(dtype=float),
                        expected[NUMERIC_FEATURES].to_numpy(dtype=float),
                        rtol=0,
                        atol=0,
                        equal_nan=False,
                    ))

        aligned[split.lower()] = actual.reset_index(drop=True)

    return aligned["training"], aligned["testing"]


# ---------------------------------------------------------------------------
# 6. Task 2 independent reproduction (all transforms are fold-local)
# ---------------------------------------------------------------------------

def build_task2_pipeline(cfg: dict) -> Pipeline:
    steps = [
        ("tfidf", TfidfVectorizer(
            ngram_range=cfg["ngram_range"],
            **TFIDF_BASE_PARAMS,
        ))
    ]
    if cfg["feature_selection"] == "chi2":
        steps.append(("select", SelectKBest(score_func=chi2, k=cfg["k"])))
    steps.append(("clf", SGDClassifier(**CLASSIFIER_PARAMS)))
    return Pipeline(steps)


def make_and_check_folds(df: pd.DataFrame, target: str, log: CheckLog):
    splitter = StratifiedGroupKFold(**CV_PARAMS)
    y = df[target].to_numpy()
    groups = df[GROUP_COL].to_numpy()
    source_ids = df[ID_COL].astype(str).to_numpy()
    folds = list(splitter.split(np.zeros(len(df), dtype=np.int8), y, groups))

    val_indices = []
    for fold_no, (tr, va) in enumerate(folds, start=1):
        train_groups = set(groups[tr])
        val_groups = set(groups[va])
        train_ids = set(source_ids[tr])
        val_ids = set(source_ids[va])
        log.require(f"Task 2 CV ({target})",
                    f"fold {fold_no}: no group overlap",
                    train_groups.isdisjoint(val_groups))
        log.require(f"Task 2 CV ({target})",
                    f"fold {fold_no}: no source_row_id overlap",
                    train_ids.isdisjoint(val_ids))
        log.require(f"Task 2 CV ({target})",
                    f"fold {fold_no}: train + validation covers dataset",
                    len(tr) + len(va) == len(df))
        val_indices.extend(va.tolist())

    log.require(f"Task 2 CV ({target})",
                "each training row appears in exactly one validation fold",
                len(val_indices) == len(df)
                and len(set(val_indices)) == len(df))
    return folds


def reproduce_task2(df: pd.DataFrame, old_summary: pd.DataFrame, log: CheckLog):
    fold_rows = []
    summary_rows = []

    for target in TARGETS:
        print(f"\nReproducing Task 2 for target: {target}")
        folds = make_and_check_folds(df, target, log)
        texts = df[TEXT_COL].astype(str).to_numpy()
        y = df[target].to_numpy()

        for cfg in CONFIGS:
            print(f"  Configuration: {cfg['config_id']}")
            current = []
            for fold_no, (tr, va) in enumerate(folds, start=1):
                pipeline = build_task2_pipeline(cfg)
                started = time.perf_counter()
                # TF-IDF and SelectKBest are fitted only on this fold's training rows.
                pipeline.fit(texts[tr], y[tr])
                predictions = pipeline.predict(texts[va])
                elapsed = time.perf_counter() - started

                score = float(f1_score(y[va], predictions, average="macro"))
                tfidf_count = len(pipeline.named_steps["tfidf"].vocabulary_)
                selected_count = (
                    int(pipeline.named_steps["select"].get_support().sum())
                    if "select" in pipeline.named_steps else tfidf_count
                )
                clf_count = int(pipeline.named_steps["clf"].n_features_in_)

                log.require(f"Task 2 CV ({target})",
                            f"{cfg['config_id']} fold {fold_no}: classifier feature count valid",
                            selected_count == clf_count,
                            f"selected={selected_count}, classifier={clf_count}")

                row = {
                    "target": target,
                    "config_id": cfg["config_id"],
                    "configuration": cfg["label"],
                    "fold": fold_no,
                    "train_rows": len(tr),
                    "val_rows": len(va),
                    "tfidf_features": tfidf_count,
                    "n_features": selected_count,
                    "macro_f1": score,
                    "elapsed_sec": round(elapsed, 4),
                }
                current.append(row)
                fold_rows.append(row)
                print(
                    f"    fold {fold_no}: Macro F1={score:.6f}; "
                    f"features={selected_count}; {elapsed:.1f}s"
                )

            scores = [r["macro_f1"] for r in current]
            feature_counts = [r["n_features"] for r in current]
            summary_rows.append({
                "target": target,
                "config_id": cfg["config_id"],
                "configuration": cfg["label"],
                "fold_1_macro_f1": scores[0],
                "fold_2_macro_f1": scores[1],
                "fold_3_macro_f1": scores[2],
                "mean_macro_f1": float(np.mean(scores)),
                "std_macro_f1": float(np.std(scores, ddof=0)),
                "mean_tfidf_features": float(np.mean(
                    [r["tfidf_features"] for r in current]
                )),
                "mean_n_features": float(np.mean(feature_counts)),
                "min_n_features": int(np.min(feature_counts)),
                "max_n_features": int(np.max(feature_counts)),
                "total_elapsed_sec": round(
                    sum(r["elapsed_sec"] for r in current), 4
                ),
            })

    new_folds = pd.DataFrame(fold_rows)
    new_summary = pd.DataFrame(summary_rows)

    required_cols = {"target", "config_id", "mean_macro_f1", "std_macro_f1"}
    log.require("Task 2 comparison", "previous Task 2 summary has required columns",
                required_cols.issubset(old_summary.columns),
                f"columns={list(old_summary.columns)}")

    comparisons = []
    for _, new in new_summary.iterrows():
        old_match = old_summary[
            (old_summary["target"] == new["target"])
            & (old_summary["config_id"] == new["config_id"])
        ]
        if old_match.empty:
            comparisons.append({
                "target": new["target"],
                "config_id": new["config_id"],
                "old_mean_macro_f1": np.nan,
                "new_mean_macro_f1": new["mean_macro_f1"],
                "mean_difference": np.nan,
                "old_std_macro_f1": np.nan,
                "new_std_macro_f1": new["std_macro_f1"],
                "std_difference": np.nan,
                "comparison_status": "OLD_RESULT_MISSING",
            })
            continue

        old = old_match.iloc[0]
        mean_diff = float(new["mean_macro_f1"] - old["mean_macro_f1"])
        std_diff = float(new["std_macro_f1"] - old["std_macro_f1"])
        status = (
            "MATCH"
            if abs(mean_diff) <= 1e-6 and abs(std_diff) <= 1e-6
            else "DIFFERENCE"
        )
        comparisons.append({
            "target": new["target"],
            "config_id": new["config_id"],
            "old_mean_macro_f1": float(old["mean_macro_f1"]),
            "new_mean_macro_f1": float(new["mean_macro_f1"]),
            "mean_difference": mean_diff,
            "old_std_macro_f1": float(old["std_macro_f1"]),
            "new_std_macro_f1": float(new["std_macro_f1"]),
            "std_difference": std_diff,
            "comparison_status": status,
        })

    comparison_df = pd.DataFrame(comparisons)

    # Fold-level comparison is retained separately for auditability.
    old_fold_path = None
    # The caller adds the original fold file after this function returns.
    return new_folds, new_summary, comparison_df


# ---------------------------------------------------------------------------
# 7. Numerical feature analysis (training set only)
# ---------------------------------------------------------------------------

def analyze_numeric_features(train_numeric: pd.DataFrame):
    numeric = train_numeric[NUMERIC_FEATURES].astype(float)
    stats = numeric.describe().T
    stats["median"] = numeric.median()
    stats["skewness"] = numeric.skew()
    stats = stats[
        ["count", "min", "max", "mean", "median", "std", "skewness"]
    ].round(4)

    correlation = numeric.corr().round(4)
    outlier_rows = []
    for col in NUMERIC_FEATURES:
        q1 = numeric[col].quantile(0.25)
        q3 = numeric[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((numeric[col] < lower) | (numeric[col] > upper)).sum())
        outlier_rows.append({
            "feature": col,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
            "outlier_percent": 100 * count / len(numeric),
        })
    outliers = pd.DataFrame(outlier_rows).round(4)

    constant = [col for col in NUMERIC_FEATURES if numeric[col].nunique(dropna=False) <= 1]
    missing = numeric.isna().sum().rename("missing_values").to_frame()
    return stats, correlation, outliers, constant, missing


# ---------------------------------------------------------------------------
# 8. Task 2 performance investigation (descriptive; no balancing/tuning)
# ---------------------------------------------------------------------------

def investigate_task2(train: pd.DataFrame):
    findings = {}

    for target in TARGETS:
        counts = train[target].value_counts(dropna=False)
        findings[f"{target}_distribution"] = counts.rename_axis("class").reset_index(name="count")
        largest = int(counts.max())
        smallest = int(counts.min())
        findings[f"{target}_imbalance_ratio"] = (
            float(largest / smallest) if smallest else np.inf
        )

        # Same exact processed text associated with multiple labels.
        text_label_counts = train.groupby(TEXT_COL, dropna=False)[target].nunique()
        ambiguous_texts = int((text_label_counts > 1).sum())
        repeated_texts = int((train[TEXT_COL].value_counts() > 1).sum())
        findings[f"{target}_text_overlap"] = {
            "unique_texts_with_multiple_labels": ambiguous_texts,
            "repeated_text_values": repeated_texts,
        }

        # Group-level label disagreement is an additional overlap/conflict signal.
        group_label_counts = train.groupby(GROUP_COL)[target].nunique()
        findings[f"{target}_group_conflicts"] = int((group_label_counts > 1).sum())

    if "label_conflict_group" in train.columns:
        flag = train["label_conflict_group"].fillna(False).astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )
        findings["flagged_conflict_rows"] = int(flag.sum())
        findings["flagged_conflict_groups"] = int(
            train.loc[flag, GROUP_COL].nunique()
        )
    else:
        findings["flagged_conflict_rows"] = None
        findings["flagged_conflict_groups"] = None

    word_counts = train[TEXT_COL].fillna("").astype(str).map(lambda x: len(x.split()))
    findings["text_length"] = {
        "mean_words": float(word_counts.mean()),
        "median_words": float(word_counts.median()),
        "min_words": int(word_counts.min()),
        "max_words": int(word_counts.max()),
        "unique_text_ratio": float(train[TEXT_COL].nunique() / len(train)),
    }
    return findings


# ---------------------------------------------------------------------------
# 9. Reusable fold-safe feature pipeline for Task 5
# ---------------------------------------------------------------------------

def build_reusable_feature_pipeline(
    ngram_range=(1, 2),
    chi2_k=None,
):
    """
    Build a fold-safe feature pipeline for Task 5.

    Fit this whole pipeline inside each CV training fold. It learns TF-IDF,
    optional Chi-square selection, and StandardScaler only from that fold.
    Chi-square is applied to nonnegative text TF-IDF before numeric features
    are integrated.
    """
    text_steps = [
        ("select_text_column", DataFrameColumnSelector(
            [TEXT_COL], one_dimensional=True
        )),
        ("tfidf", TfidfVectorizer(
            ngram_range=ngram_range,
            **TFIDF_BASE_PARAMS,
        )),
    ]
    if chi2_k is not None:
        if chi2_k not in (3000, 10000):
            raise ValueError("chi2_k must be None, 3000, or 10000.")
        text_steps.append(("chi2", SelectKBest(score_func=chi2, k=chi2_k)))

    numeric_pipeline = Pipeline([
        ("select_numeric", DataFrameColumnSelector(NUMERIC_FEATURES)),
        ("scale_numeric", StandardScaler()),
    ])

    features = FeatureUnion([
        ("text_features", Pipeline(text_steps)),
        ("numeric_features", numeric_pipeline),
    ])
    return Pipeline([("features", features)])


# ---------------------------------------------------------------------------
# 10. Scale numeric features and integrate with saved sparse TF-IDF
# ---------------------------------------------------------------------------

def integrate_features(tfidf_artifacts, train_numeric, test_numeric, log: CheckLog):
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(train_numeric[NUMERIC_FEATURES].astype(float))
    # Test uses the training-fitted scaler; no test fitting occurs.
    scaled_test = scaler.transform(test_numeric[NUMERIC_FEATURES].astype(float))

    log.require("Scaling", "scaled training values are finite",
                np.isfinite(scaled_train).all())
    log.require("Scaling", "scaled testing values are finite",
                np.isfinite(scaled_test).all())
    log.require("Scaling", "training scaled means are approximately zero",
                np.allclose(scaled_train.mean(axis=0), 0, atol=1e-8))
    log.require("Scaling", "training scaled standard deviations are approximately one",
                np.allclose(scaled_train.std(axis=0), 1, atol=1e-6))
    log.require("Scaling", "scaler was fitted on training rows only",
                np.allclose(scaler.mean_, train_numeric[NUMERIC_FEATURES].mean().to_numpy(dtype=float)))

    scaled_train_sparse = sparse.csr_matrix(scaled_train, dtype=np.float64)
    scaled_test_sparse = sparse.csr_matrix(scaled_test, dtype=np.float64)

    matrices = {}
    for key in ("unigram", "bigram"):
        x_train = sparse.hstack(
            [tfidf_artifacts[key]["train"], scaled_train_sparse],
            format="csr",
        )
        x_test = sparse.hstack(
            [tfidf_artifacts[key]["test"], scaled_test_sparse],
            format="csr",
        )

        expected_features = (
            EXPECTED_UNIGRAM_FEATURES if key == "unigram"
            else EXPECTED_BIGRAM_FEATURES
        ) + len(NUMERIC_FEATURES)

        log.require("Integration", f"{key}: train row count preserved",
                    x_train.shape[0] == len(train_numeric))
        log.require("Integration", f"{key}: test row count preserved",
                    x_test.shape[0] == len(test_numeric))
        log.require("Integration", f"{key}: train/test column count matches",
                    x_train.shape[1] == x_test.shape[1])
        log.check("Integration", f"{key}: expected integrated feature count",
                  x_train.shape[1] == expected_features,
                  f"actual={x_train.shape[1]}, expected={expected_features}")
        log.require("Integration", f"{key}: output matrices are CSR",
                    sparse.isspmatrix_csr(x_train)
                    and sparse.isspmatrix_csr(x_test))
        log.require("Integration", f"{key}: output matrices are finite",
                    np.isfinite(x_train.data).all()
                    and np.isfinite(x_test.data).all())

        matrices[key] = {"train": x_train, "test": x_test}

    return scaler, scaled_train, scaled_test, matrices


# ---------------------------------------------------------------------------
# 11. Save only requested output artifacts
# ---------------------------------------------------------------------------

def save_outputs(
    train, test, scaler, matrices, task2_folds, task2_comparison,
    task2_fold_old, task2_summary_new, task2_findings, numeric_stats,
    correlation, outliers, constant_features, missing_numeric,
    tfidf_artifacts, log: CheckLog,
):
    OWNER_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(OWNER_DIR / "unigram_integrated_train.npz",
                    matrices["unigram"]["train"])
    sparse.save_npz(OWNER_DIR / "unigram_integrated_test.npz",
                    matrices["unigram"]["test"])
    sparse.save_npz(OWNER_DIR / "bigram_integrated_train.npz",
                    matrices["bigram"]["train"])
    sparse.save_npz(OWNER_DIR / "bigram_integrated_test.npz",
                    matrices["bigram"]["test"])
    joblib.dump(scaler, OWNER_DIR / "numerical_scaler.joblib")

    task2_comparison.to_csv(OWNER_DIR / "task2_verification.csv", index=False)
    task2_folds.to_csv(OWNER_DIR / "task2_verification_fold_results.csv", index=False)

    pd.DataFrame({
        ID_COL: train[ID_COL],
        GROUP_COL: train[GROUP_COL],
    }).to_csv(OWNER_DIR / "train_row_ids.csv", index=False)

    pd.DataFrame({
        ID_COL: test[ID_COL],
        GROUP_COL: test[GROUP_COL],
    }).to_csv(OWNER_DIR / "test_row_ids.csv", index=False)

    config = {
        "task": "Task 4 - Feature Scaling, Integration & Verification",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "inputs": {
            "train": str(TRAIN_PATH.relative_to(ROOT)),
            "test": str(TEST_PATH.relative_to(ROOT)),
            "task3_train_features": str(TRAIN_EXTRA_PATH.relative_to(ROOT)),
            "task3_test_features": str(TEST_EXTRA_PATH.relative_to(ROOT)),
        },
        "numeric_feature_order": NUMERIC_FEATURES,
        "scaling": {
            "method": "StandardScaler",
            "fit_on": "training data only",
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "text_features": {
            "unigram_features": int(tfidf_artifacts["unigram"]["train"].shape[1]),
            "bigram_features": int(tfidf_artifacts["bigram"]["train"].shape[1]),
        },
        "integrated_matrices": {
            key: {
                "train_shape": list(matrices[key]["train"].shape),
                "test_shape": list(matrices[key]["test"].shape),
                "train_sparse_mb": sparse_mb(matrices[key]["train"]),
                "test_sparse_mb": sparse_mb(matrices[key]["test"]),
                "format": "CSR",
                "feature_order": "TF-IDF text features first, then the five scaled numeric features",
            }
            for key in ("unigram", "bigram")
        },
        "task2_verification": {
            "cv": {
                "splitter": "StratifiedGroupKFold",
                **CV_PARAMS,
                "groups": GROUP_COL,
            },
            "classifier": {"model": "SGDClassifier", "params": CLASSIFIER_PARAMS},
            "tfidf_params": {
                k: (str(v) if isinstance(v, type) else v)
                for k, v in TFIDF_BASE_PARAMS.items()
            },
            "configurations": [
                {
                    **cfg,
                    "ngram_range": list(cfg["ngram_range"]),
                }
                for cfg in CONFIGS
            ],
            "comparison_rows": len(task2_comparison),
        },
        "reusable_pipeline": {
            "function": "build_reusable_feature_pipeline",
            "supports": [
                "Unigrams",
                "Unigrams + Bigrams",
                "Chi-square k=3000 or k=10000 on text branch only",
                "StandardScaler on numeric branch",
                "FeatureUnion sparse integration",
                "fold-local fitting when pipeline.fit is called inside each CV fold",
            ],
        },
        "validation": {
            "passed": sum(r["status"] == "PASS" for r in log.rows),
            "total": len(log.rows),
            "failed": sum(r["status"] == "FAIL" for r in log.rows),
        },
    }
    (OWNER_DIR / "feature_config.json").write_text(
        json.dumps(config, indent=2, default=json_safe),
        encoding="utf-8",
    )

    # Verify that the saved matrices and scaler can be reloaded exactly.
    for key in ("unigram", "bigram"):
        for split in ("train", "test"):
            path = OWNER_DIR / f"{key}_integrated_{split}.npz"
            loaded = sparse.load_npz(path).tocsr()
            original = matrices[key][split]
            log.require("Saved outputs", f"{path.name}: reload preserves shape",
                        loaded.shape == original.shape)
            log.require("Saved outputs", f"{path.name}: reload preserves values",
                        matrix_close(loaded, original, atol=0))
    reloaded_scaler = joblib.load(OWNER_DIR / "numerical_scaler.joblib")
    log.require("Saved outputs", "numerical_scaler.joblib reloads",
                np.allclose(reloaded_scaler.mean_, scaler.mean_))

    for filename in (
        "task2_verification.csv",
        "task2_verification_fold_results.csv",
        "train_row_ids.csv",
        "test_row_ids.csv",
        "feature_config.json",
    ):
        path = OWNER_DIR / filename
        log.require("Saved outputs", f"{filename} exists and is nonempty",
                    path.is_file() and path.stat().st_size > 0)

    # Refresh the persisted validation totals after all Saved outputs checks.
    # This keeps feature_config.json consistent with the final report and console.
    config["validation"] = {
        "passed": sum(r["status"] == "PASS" for r in log.rows),
        "total": len(log.rows),
        "failed": sum(r["status"] == "FAIL" for r in log.rows),
    }
    (OWNER_DIR / "feature_config.json").write_text(
        json.dumps(config, indent=2, default=json_safe),
        encoding="utf-8",
    )

    return config


# ---------------------------------------------------------------------------
# 12. Full report
# ---------------------------------------------------------------------------

def write_report(
    train, test, train_numeric, test_numeric,
    task2_comparison, task2_findings, numeric_stats, correlation,
    outliers, constant_features, missing_numeric, matrices, scaler,
    tfidf_artifacts, task2_dir, config, log: CheckLog,
):
    queue_dist = task2_findings["queue_distribution"]
    priority_dist = task2_findings["priority_distribution"]
    validation_df = pd.DataFrame(log.rows)

    task2_notes = []
    for target in TARGETS:
        ratio = task2_findings[f"{target}_imbalance_ratio"]
        overlap = task2_findings[f"{target}_text_overlap"]
        group_conflicts = task2_findings[f"{target}_group_conflicts"]
        task2_notes.append(
            f"- **{target}:** imbalance ratio = {ratio:.2f}; "
            f"identical text values associated with multiple labels = "
            f"{overlap['unique_texts_with_multiple_labels']}; "
            f"groups with more than one {target} label = {group_conflicts}."
        )

    conflict_note = (
        f"- `label_conflict_group` flagged rows = "
        f"{task2_findings['flagged_conflict_rows']}; flagged groups = "
        f"{task2_findings['flagged_conflict_groups']}."
        if task2_findings["flagged_conflict_rows"] is not None
        else "- `label_conflict_group` was not available in the training input."
    )

    comparison_status_counts = (
        task2_comparison["comparison_status"].value_counts().to_dict()
        if not task2_comparison.empty else {}
    )

    lines = [
        "# SmartTicket-NLP — Task 4: Feature Scaling, Integration & Verification",
        "",
        "## 1. Project Information",
        "",
        f"- Generated: {config['generated_at']}",
        f"- Task owner output folder: `{OWNER_DIR.relative_to(ROOT).as_posix()}`",
        f"- Python: {config['environment']['python']}; scikit-learn: "
        f"{config['environment']['scikit_learn']}; SciPy: "
        f"{config['environment']['scipy']}; NumPy: "
        f"{config['environment']['numpy']}; pandas: "
        f"{config['environment']['pandas']}",
        "",
        "## 2. Task Objective",
        "",
        "Validate the outputs of Tasks 1–3, independently reproduce Task 2's "
        "training-only experiments, analyze the five numerical features, fit "
        "StandardScaler on training data only, and integrate numeric features "
        "with the existing sparse TF-IDF matrices. No final model selection, "
        "hyperparameter tuning, class balancing, or final test evaluation is performed.",
        "",
        "## 3. Input Validation",
        "",
        f"- Training rows: {len(train)} (expected {EXPECTED_TRAIN_ROWS}).",
        f"- Final test rows: {len(test)} (expected {EXPECTED_TEST_ROWS}).",
        f"- Task 2 comparison artifacts loaded from: `{task2_dir.relative_to(ROOT).as_posix()}`.",
        f"- Task 3 numeric files: `{TRAIN_EXTRA_PATH.relative_to(ROOT).as_posix()}` and "
        f"`{TEST_EXTRA_PATH.relative_to(ROOT).as_posix()}`.",
        "",
        "## 4. Previous Stages Verification",
        "",
        "Task 1 saved vectorizers were reloaded and used to transform the original "
        "training and test text. Those rebuilt matrices were compared with the "
        "saved NPZ matrices. Task 3 features were independently recalculated from "
        "the source datasets using the definitions in the supplied Task 3 script, "
        "then compared row-by-row with the saved feature CSVs.",
        "",
        f"- Unigram TF-IDF dimensions: train {tfidf_artifacts['unigram']['train'].shape}; "
        f"test {tfidf_artifacts['unigram']['test'].shape}.",
        f"- Unigrams + Bigrams dimensions: train {tfidf_artifacts['bigram']['train'].shape}; "
        f"test {tfidf_artifacts['bigram']['test'].shape}.",
        f"- Task 3 feature order: `{', '.join(NUMERIC_FEATURES)}`.",
        "",
        "## 5. Task 2 Reproducibility",
        "",
        "The four configurations were rerun for both `queue` and `priority` using "
        "`SGDClassifier(loss='hinge', alpha=0.0001, max_iter=1000, tol=0.001, "
        "random_state=42)` and `StratifiedGroupKFold(n_splits=3, shuffle=True, "
        "random_state=42)` grouped by `group_id`. TF-IDF and Chi-square selection "
        "were fitted inside each fold's training partition through a Pipeline. "
        "The held-out final test set and the precomputed full-training TF-IDF "
        "matrices were not used in these experiments.",
        "",
        dataframe_markdown(task2_comparison),
        "",
        f"- Comparison statuses: `{comparison_status_counts}`.",
        "- Standard deviation is the population standard deviation (`ddof=0`), "
        "matching the Task 2 implementation.",
        "",
        "## 6. Task 2 Performance Analysis",
        "",
        "### Queue distribution",
        "",
        dataframe_markdown(queue_dist),
        "",
        "### Priority distribution",
        "",
        dataframe_markdown(priority_dist),
        "",
        *task2_notes,
        conflict_note,
        f"- Text length from `processed_text`: mean {task2_findings['text_length']['mean_words']:.2f} "
        f"words, median {task2_findings['text_length']['median_words']:.2f}, "
        f"range {task2_findings['text_length']['min_words']}–"
        f"{task2_findings['text_length']['max_words']} words.",
        f"- Unique processed-text ratio: "
        f"{task2_findings['text_length']['unique_text_ratio']:.4f}.",
        "",
        "Interpretation: class imbalance is quantified from the training labels. "
        "Repeated identical text with different labels and group-level label "
        "disagreement are measurable overlap/conflict signals. Short or repetitive "
        "text may limit available evidence. The baseline is a linear hinge-loss "
        "classifier, and the whitespace token pattern (`\\\\S+`) preserves punctuation "
        "inside tokens; these are methodological limitations, not proof of a coding "
        "error. No balancing, tuning, or model change was performed.",
        "",
        "## 7. Numerical Feature Analysis",
        "",
        dataframe_markdown(numeric_stats, index=True),
        "",
        "## 8. Feature Correlation",
        "",
        dataframe_markdown(correlation, index=True),
        "",
        "Correlations are descriptive only. No feature was removed because of "
        "correlation, and no outlier was deleted.",
        "",
        "### Outlier analysis (training data, 1.5 × IQR rule)",
        "",
        dataframe_markdown(outliers),
        "",
        f"- Constant features: `{constant_features if constant_features else 'None'}`.",
        "",
        "### Missing values",
        "",
        dataframe_markdown(missing_numeric, index=True),
        "",
        "## 9. Feature Scaling",
        "",
        "The five numerical columns were scaled with `StandardScaler`. This puts "
        "features measured on different numeric ranges onto comparable centered "
        "and scaled units. The scaler was fitted only on the 15,497 training rows "
        "and then applied unchanged to the final test rows. TF-IDF columns were "
        "not scaled. The saved scaler is `numerical_scaler.joblib`.",
        "",
        f"- Training scaler means: `{np.round(scaler.mean_, 6).tolist()}`.",
        f"- Training scaler scales: `{np.round(scaler.scale_, 6).tolist()}`.",
        "",
        "## 10. Feature Integration",
        "",
        "Integration used `scipy.sparse.hstack` with `format='csr'`. Text TF-IDF "
        "columns come first, followed by the five scaled numeric columns in this "
        f"order: `{', '.join(NUMERIC_FEATURES)}`.",
        "",
        "## 11. Feature Matrix Dimensions",
        "",
        "| Configuration | Train shape | Test shape | Train sparse MB | Test sparse MB |",
        "|---|---:|---:|---:|---:|",
        f"| Unigrams + numerical | {matrices['unigram']['train'].shape} | "
        f"{matrices['unigram']['test'].shape} | "
        f"{sparse_mb(matrices['unigram']['train']):.2f} | "
        f"{sparse_mb(matrices['unigram']['test']):.2f} |",
        f"| Unigrams + Bigrams + numerical | {matrices['bigram']['train'].shape} | "
        f"{matrices['bigram']['test'].shape} | "
        f"{sparse_mb(matrices['bigram']['train']):.2f} | "
        f"{sparse_mb(matrices['bigram']['test']):.2f} |",
        "",
        "Expected dimensions are 3,064 and 47,718 columns respectively when the "
        "Task 1 text vocabularies contain 3,059 and 47,713 features. The actual "
        "dimensions above are authoritative; any mismatch is also recorded in "
        "the validation table.",
        "",
        "## 12. Memory Efficiency",
        "",
        "All integrated outputs remain CSR sparse matrices. No full TF-IDF matrix "
        "was converted to a dense array. Only the five-column numerical block was "
        "scaled as a dense array before conversion to CSR for integration.",
        "",
        "## 13. Reusable Feature Pipeline",
        "",
        "`build_reusable_feature_pipeline(ngram_range=(1, 1) or (1, 2), "
        "chi2_k=None/3000/10000)` is included in `04_Feature_Integration.py`. "
        "Its shared `DataFrameColumnSelector` is imported from "
        "`Feature Engineering/feature_transformers.py` so serialized pipelines "
        "can be reloaded by Task 5. "
        "It uses a text branch (TF-IDF then optional Chi-square) and a numerical "
        "branch (StandardScaler), then combines them with FeatureUnion. For Task 5, "
        "fit the complete pipeline separately inside each training fold so the "
        "vocabulary, IDF, selector, and scaler are learned from that fold only.",
        "",
        "## 14. Data Leakage Prevention",
        "",
        "- Training/test IDs and groups are checked for overlap.",
        "- `source_row_id` and `group_id` are retained only in the separate row-ID files.",
        "- `queue`, `priority`, `answer`, language metadata, and identifiers are not "
        "included in the numerical or text feature matrices.",
        "- Task 2 reproduction uses training data only and fold-local fitting.",
        "- StandardScaler is fitted on training numeric features only.",
        "- Final test data is transformed, never used to fit or select features.",
        "",
        "## 15. Validation Results",
        "",
        dataframe_markdown(validation_df),
        "",
        f"**Validation checks passed: {(validation_df['status'] == 'PASS').sum()} / "
        f"{len(validation_df)}. Failed: {(validation_df['status'] == 'FAIL').sum()}.**",
        "",
        "## 16. Output Files",
        "",
        *[
            f"- `Features/Remas/{name}`"
            for name in [
                "unigram_integrated_train.npz",
                "unigram_integrated_test.npz",
                "bigram_integrated_train.npz",
                "bigram_integrated_test.npz",
                "numerical_scaler.joblib",
                "feature_config.json",
                "task2_verification.csv",
                "task2_verification_fold_results.csv",
                "train_row_ids.csv",
                "test_row_ids.csv",
            ]
        ],
        "- `Reports/FeatureEngineering/04_Feature_Integration_Report.md`",
        "",
        "## 17. Limitations",
        "",
        "- Numeric features describe text length and subject availability, not semantic meaning.",
        "- Outliers and correlated variables are reported but not removed.",
        "- Differences from the previous Task 2 run may arise from environment or "
        "implementation differences; the measured deltas are provided above.",
        "- This task does not select a final feature representation or train/evaluate "
        "a final model.",
        "",
        "## 18. Conclusion",
        "",
        "Task 4 validates prior artifacts, independently reproduces the Task 2 "
        "baseline experiments, analyzes and scales the five numeric features, and "
        "creates sparse integrated matrices for downstream work. Actual PASS/FAIL "
        "statuses are generated from executed checks rather than hard-coded.",
        "",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 13. Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("SmartTicket-NLP | TASK 4: Feature Scaling, Integration & Verification")
    print("=" * 72)

    log = CheckLog()

    (
        train, test, train_extra, test_extra,
        task2_dir, old_summary, old_folds, old_config,
    ) = load_inputs()

    print("\n1. Validating source datasets...")
    validate_source_datasets(train, test, log)

    print("\n2. Verifying Task 1 TF-IDF artifacts...")
    tfidf_artifacts = verify_task1(train, test, log)

    print("\n3. Verifying Task 3 numerical features...")
    train_numeric, test_numeric = verify_task3_features(
        train, test, train_extra, test_extra, log
    )

    print("\n4. Checking Task 2 configuration consistency...")
    log.check(
        "Task 2 config",
        "saved config identifies Task 2",
        "Task 2" in str(old_config.get("task", "")),
        str(old_config.get("task", "")),
    )
    log.check(
        "Task 2 config",
        "saved CV splitter is StratifiedGroupKFold",
        old_config.get("cv_params", {}).get("splitter") == "StratifiedGroupKFold",
    )
    log.check(
        "Task 2 config",
        "saved classifier is SGDClassifier hinge",
        old_config.get("classifier", {}).get("model") == "SGDClassifier"
        and old_config.get("classifier", {}).get("params", {}).get("loss") == "hinge",
    )

    print("\n5. Independently reproducing Task 2...")
    task2_folds, task2_summary_new, task2_comparison = reproduce_task2(
        train, old_summary, log
    )

    # Compare individual fold scores when the previous fold file has the expected schema.
    old_fold_required = {"target", "config_id", "fold", "macro_f1"}
    if old_fold_required.issubset(old_folds.columns):
        merged = task2_folds.merge(
            old_folds[list(old_fold_required)].rename(
                columns={"macro_f1": "old_macro_f1"}
            ),
            on=["target", "config_id", "fold"],
            how="left",
        )
        merged["fold_difference"] = merged["macro_f1"] - merged["old_macro_f1"]
        merged["fold_comparison_status"] = np.where(
            merged["old_macro_f1"].isna(),
            "OLD_FOLD_MISSING",
            np.where(
                merged["fold_difference"].abs() <= 1e-6,
                "MATCH",
                "DIFFERENCE",
            ),
        )
        task2_folds = merged
    else:
        task2_folds["old_macro_f1"] = np.nan
        task2_folds["fold_difference"] = np.nan
        task2_folds["fold_comparison_status"] = "OLD_FOLD_COLUMNS_MISSING"

    # Explicitly validate both the eight summary comparisons and all 24 fold scores.
    n_summary_not_match = int(
        (task2_comparison["comparison_status"] != "MATCH").sum()
    )
    log.require(
        "Task 2 reproducibility",
        "all 8 Task 2 vs Task 4 mean/std comparisons match",
        len(task2_comparison) == 8 and n_summary_not_match == 0,
        f"{n_summary_not_match} of {len(task2_comparison)} comparisons are not MATCH",
    )

    n_fold_not_match = int(
        (task2_folds["fold_comparison_status"] != "MATCH").sum()
    )
    log.require(
        "Task 2 reproducibility",
        "all 24 fold-level Macro F1 scores match",
        len(task2_folds) == 24 and n_fold_not_match == 0,
        f"{n_fold_not_match} of {len(task2_folds)} fold scores are not MATCH",
    )

    print("\n6. Analyzing numerical features (training only)...")
    numeric_stats, correlation, outliers, constant_features, missing_numeric = (
        analyze_numeric_features(train_numeric)
    )

    print("\n7. Investigating Task 2 performance...")
    task2_findings = investigate_task2(train)

    print("\n8. Scaling and integrating features...")
    scaler, scaled_train, scaled_test, matrices = integrate_features(
        tfidf_artifacts, train_numeric, test_numeric, log
    )

    print("\n9. Saving requested deliverables...")
    config = save_outputs(
        train, test, scaler, matrices, task2_folds, task2_comparison,
        old_folds, task2_summary_new, task2_findings, numeric_stats,
        correlation, outliers, constant_features, missing_numeric,
        tfidf_artifacts, log,
    )

    print("\n10. Writing comprehensive report...")
    write_report(
        train, test, train_numeric, test_numeric,
        task2_comparison, task2_findings, numeric_stats, correlation,
        outliers, constant_features, missing_numeric, matrices, scaler,
        tfidf_artifacts, task2_dir, config, log,
    )

    print("\n" + "=" * 72)
    print("TASK 4 FINISHED")
    print("=" * 72)
    print(f"Checks passed: {sum(r['status'] == 'PASS' for r in log.rows)}")
    print(f"Checks failed: {sum(r['status'] == 'FAIL' for r in log.rows)}")
    print(f"Features folder: {OWNER_DIR}")
    print(f"Report: {REPORT_PATH}")
    print("\nReview any FAIL entries in the report; do not edit previous-task files.")


if __name__ == "__main__":
    try:
        main()
    except (ValidationError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"\nTASK 4 STOPPED: {exc}", file=sys.stderr)
        print(
            "No previous-task input files were modified. "
            "Resolve the reported issue, then rerun Task 4.",
            file=sys.stderr,
        )
        sys.exit(1)