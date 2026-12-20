"""
SmartTicket-NLP | Model Three: Multinomial Naive Bayes
Trains separate Queue and Priority classifiers using the project's shared
3-fold group-aware splits. The test set is never loaded or used.

Run from the project root:
    python Models/Model_Three/train_multinomial_nb.py
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TARGETS = ("queue", "priority")
N_FOLDS = 3
NUM_COLS = (
    "word_count",
    "char_count",
    "subject_length",
    "body_length",
    "has_subject",
)

# The previous best alpha was at the lower boundary (0.1), so the search
# now includes smaller values. Selection remains based on mean Macro F1.
ALPHAS = (0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0)
PRIOR_MODES = ("empirical", "uniform", "sqrt")

TFIDF_PARAMS = {
    "dtype": np.float32,
    "lowercase": False,
    "max_df": 0.95,
    "min_df": 2,
    "ngram_range": (1, 2),
    "sublinear_tf": True,
    "token_pattern": r"\S+",
    "norm": "l2",
}


# ---------------------------------------------------------------------------
# Paths and general helpers
# ---------------------------------------------------------------------------

def find_project_root(start: Path) -> Path:
    for candidate in (start, *start.parents, Path.cwd(), *Path.cwd().parents):
        if (
            (candidate / "Data" / "Processed").is_dir()
            and (candidate / "Models" / "Shared").is_dir()
        ):
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find project root. Expected Data/Processed and Models/Shared."
    )


ROOT = find_project_root(Path(__file__).resolve().parent)
SHARED_DIR = ROOT / "Models" / "Shared"
OUTPUT_DIR = ROOT / "Models" / "Model_Three"
RESULTS_DIR = OUTPUT_DIR / "results"
MODELS_DIR = OUTPUT_DIR / "models"
VALIDATION_DIR = OUTPUT_DIR / "validation"

for directory in (RESULTS_DIR, MODELS_DIR, VALIDATION_DIR):
    directory.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = ROOT / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz"
EXTRA_PATH = ROOT / "Features" / "Remas" / "extra_features_train.csv"
ROW_IDS_PATH = SHARED_DIR / "train_row_ids.csv"
SAVED_BIGRAM_PATH = ROOT / "Features" / "Remas" / "bigram_integrated_train.npz"


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required project file was not found: {path}")


def assert_non_negative(matrix, name: str) -> float:
    """Validate MultinomialNB input; implicit sparse zeros are non-negative."""
    if sp.issparse(matrix):
        minimum = float(matrix.data.min()) if matrix.nnz else 0.0
    else:
        minimum = float(np.min(matrix))
    if not np.isfinite(minimum) or minimum < 0:
        raise ValueError(f"{name} contains invalid/negative values; minimum={minimum}")
    return minimum


def calculate_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def make_class_prior(mode: str, y_train: np.ndarray):
    """Create class priors from the current training fold only."""
    if mode == "empirical":
        return True, None
    if mode == "uniform":
        return False, None
    if mode == "sqrt":
        classes, counts = np.unique(y_train, return_counts=True)
        # np.unique sorts labels; sklearn's MultinomialNB uses sorted classes.
        prior = np.sqrt(counts.astype(np.float64))
        prior /= prior.sum()
        return True, prior
    raise ValueError(f"Unknown prior mode: {mode}")


def build_fold_features(
    target: str,
    texts: np.ndarray,
    numeric: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray | None = None,
):
    """
    Fit vectorizer/scaler on training indices only, then transform validation.
    Queue = TF-IDF. Priority = TF-IDF + five non-negative scaled features.
    """
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    x_train = vectorizer.fit_transform(texts[train_indices])
    x_validation = (
        vectorizer.transform(texts[validation_indices])
        if validation_indices is not None
        else None
    )

    scaler = None
    if target == "priority":
        scaler = MinMaxScaler(feature_range=(0, 1), clip=True)
        numeric_train = scaler.fit_transform(numeric[train_indices])
        x_train = hstack(
            [x_train, csr_matrix(numeric_train, dtype=np.float32)], format="csr"
        )
        if validation_indices is not None:
            numeric_validation = scaler.transform(numeric[validation_indices])
            x_validation = hstack(
                [x_validation, csr_matrix(numeric_validation, dtype=np.float32)],
                format="csr",
            )

    return vectorizer, scaler, x_train, x_validation


def load_shared_splits(target: str, groups: np.ndarray, n_rows: int):
    """Load and strictly validate the pre-existing shared fold indices."""
    split_path = SHARED_DIR / f"{target}_cv_splits.npz"
    require_file(split_path)

    splits = {}
    validation_coverage = []

    with np.load(split_path, allow_pickle=False) as split_file:
        expected_keys = {
            f"fold_{fold}_{part}"
            for fold in range(1, N_FOLDS + 1)
            for part in ("train", "validation")
        }
        actual_keys = set(split_file.files)
        if actual_keys != expected_keys:
            raise ValueError(
                f"{split_path.name} keys do not match the expected convention.\n"
                f"Expected: {sorted(expected_keys)}\n"
                f"Found: {sorted(actual_keys)}"
            )

        for fold in range(1, N_FOLDS + 1):
            train_idx = np.asarray(split_file[f"fold_{fold}_train"], dtype=int)
            valid_idx = np.asarray(
                split_file[f"fold_{fold}_validation"], dtype=int
            )

            if train_idx.ndim != 1 or valid_idx.ndim != 1:
                raise ValueError(f"{target} fold {fold}: indices must be 1-D.")
            if (
                np.any(train_idx < 0)
                or np.any(valid_idx < 0)
                or np.any(train_idx >= n_rows)
                or np.any(valid_idx >= n_rows)
            ):
                raise IndexError(f"{target} fold {fold}: index outside dataset.")
            if len(np.unique(train_idx)) != len(train_idx):
                raise ValueError(f"{target} fold {fold}: duplicate train indices.")
            if len(np.unique(valid_idx)) != len(valid_idx):
                raise ValueError(f"{target} fold {fold}: duplicate validation indices.")
            if np.intersect1d(train_idx, valid_idx).size:
                raise ValueError(f"{target} fold {fold}: train/validation overlap.")
            if len(train_idx) + len(valid_idx) != n_rows:
                raise ValueError(f"{target} fold {fold}: split does not cover all rows.")

            group_overlap = np.intersect1d(
                np.unique(groups[train_idx]), np.unique(groups[valid_idx])
            )
            if group_overlap.size:
                raise ValueError(
                    f"{target} fold {fold}: {group_overlap.size} group IDs overlap."
                )

            splits[fold] = (train_idx, valid_idx)
            validation_coverage.extend(valid_idx.tolist())

    if sorted(validation_coverage) != list(range(n_rows)):
        raise ValueError(
            f"{target}: validation folds must cover every row exactly once."
        )

    return splits


def audit_previous_matrix(path: Path) -> dict:
    """
    Read-only audit. This matrix is never used for model training.
    Supports scipy.sparse.save_npz format.
    """
    if not path.exists():
        return {
            "file_found": False,
            "note": "Optional previous-stage matrix was not found; it was not required.",
        }

    try:
        matrix = sp.load_npz(path).tocsr()
        min_value = float(matrix.data.min()) if matrix.nnz else 0.0
        return {
            "file_found": True,
            "shape": list(matrix.shape),
            "minimum_stored_value": min_value,
            "negative_stored_entries": int(np.sum(matrix.data < 0)),
            "used_for_training": False,
            "note": (
                "Read-only audit only. Cross-validation features are rebuilt "
                "inside each training fold."
            ),
        }
    except Exception as exc:
        return {
            "file_found": True,
            "audit_completed": False,
            "error": str(exc),
            "used_for_training": False,
            "note": "Audit failed; this optional matrix was not used.",
        }



def write_model_requirements(output_dir: Path) -> Path:
    """
    Write a model-specific requirements file using the exact versions
    available in the environment that runs this script.
    """
    packages = {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    requirements_path = output_dir / "requirements.txt"
    lines = [
        "# SmartTicket-NLP | Model Three: Multinomial Naive Bayes",
        f"# Generated using Python {platform.python_version()}",
        "# These are the direct runtime dependencies imported by this model.",
        "# Recreate the environment with: python -m pip install -r requirements.txt",
        "",
    ]
    lines.extend(f"{package}=={version}" for package, version in packages.items())
    requirements_path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    return requirements_path


# ---------------------------------------------------------------------------
# Main training workflow
# ---------------------------------------------------------------------------

def main() -> None:
    start_time = time.time()
    print(f"Project root: {ROOT}")

    requirements_path = write_model_requirements(OUTPUT_DIR)
    print(f"Model requirements written to: {requirements_path}")

    for required_path in (TRAIN_PATH, EXTRA_PATH, ROW_IDS_PATH):
        require_file(required_path)

    data = pd.read_csv(TRAIN_PATH)
    extra = pd.read_csv(EXTRA_PATH)
    row_ids = pd.read_csv(ROW_IDS_PATH)

    required_columns = {
        "processed_text",
        "queue",
        "priority",
        "source_row_id",
        "group_id",
    }
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {sorted(missing_columns)}")

    missing_numeric = set(NUM_COLS) - set(extra.columns)
    if missing_numeric:
        raise ValueError(f"Extra features are missing columns: {sorted(missing_numeric)}")

    if len(data) != len(extra) or len(data) != len(row_ids):
        raise ValueError("Training, extra-feature, and shared-ID row counts differ.")

    alignment_checks = {
        "source_row_id_matches_shared": data["source_row_id"].equals(
            row_ids["source_row_id"]
        ),
        "group_id_matches_shared": data["group_id"].equals(row_ids["group_id"]),
        "source_row_id_matches_extra": data["source_row_id"].equals(
            extra["source_row_id"]
        ),
        "group_id_matches_extra": data["group_id"].equals(extra["group_id"]),
        "source_row_id_unique": bool(data["source_row_id"].is_unique),
        "no_missing_targets": bool(data[list(TARGETS)].notna().all().all()),
        "no_empty_text": bool(
            data["processed_text"].fillna("").astype(str).str.strip().ne("").all()
        ),
    }
    if not all(alignment_checks.values()):
        raise ValueError(f"Row-alignment/data checks failed: {alignment_checks}")

    texts = data["processed_text"].astype(str).to_numpy()
    numeric_frame = extra.loc[:, NUM_COLS].apply(pd.to_numeric, errors="raise")
    numeric = numeric_frame.to_numpy(dtype=np.float64)

    if not np.isfinite(numeric).all():
        raise ValueError("Numeric features contain NaN or infinite values.")
    if np.any(numeric < 0):
        raise ValueError("Raw numeric features contain negative values.")

    expected_classes = {"queue": 10, "priority": 3}
    actual_classes = {target: int(data[target].nunique()) for target in TARGETS}
    if actual_classes != expected_classes:
        raise ValueError(
            f"Unexpected target class counts: {actual_classes}; "
            f"expected {expected_classes}."
        )

    audit = audit_previous_matrix(SAVED_BIGRAM_PATH)
    groups = data["group_id"].to_numpy()

    splits_by_target = {
        target: load_shared_splits(target, groups, len(data))
        for target in TARGETS
    }

    fold_alignment_rows = []
    class_count_rows = []
    result_rows = []
    per_class_reports = {}
    nonnegative_rows = []

    # ---------------- Cross-validation and hyperparameter search -------------
    total_configs = len(ALPHAS) * len(PRIOR_MODES)
    for target in TARGETS:
        y = data[target].astype(str).to_numpy()

        for fold in range(1, N_FOLDS + 1):
            train_idx, valid_idx = splits_by_target[target][fold]

            fold_alignment_rows.append(
                {
                    "target": target,
                    "fold": fold,
                    "train_rows": len(train_idx),
                    "validation_rows": len(valid_idx),
                    "group_overlap": 0,
                    "index_overlap": 0,
                }
            )

            for part_name, indices in (
                ("train", train_idx),
                ("validation", valid_idx),
            ):
                counts = pd.Series(y[indices]).value_counts()
                for label, count in counts.items():
                    class_count_rows.append(
                        {
                            "target": target,
                            "fold": fold,
                            "part": part_name,
                            "class": label,
                            "count": int(count),
                            "share": float(count / len(indices)),
                        }
                    )

            vectorizer, scaler, x_train, x_valid = build_fold_features(
                target, texts, numeric, train_idx, valid_idx
            )

            min_train = assert_non_negative(
                x_train, f"{target} fold {fold} training matrix"
            )
            min_valid = assert_non_negative(
                x_valid, f"{target} fold {fold} validation matrix"
            )
            nonnegative_rows.append(
                {
                    "target": target,
                    "fold": fold,
                    "n_features": x_train.shape[1],
                    "train_min_value": min_train,
                    "validation_min_value": min_valid,
                    "status": "PASS",
                }
            )

            for prior_mode in PRIOR_MODES:
                fit_prior, class_prior = make_class_prior(prior_mode, y[train_idx])

                for alpha in ALPHAS:
                    classifier = MultinomialNB(
                        alpha=float(alpha),
                        fit_prior=fit_prior,
                        class_prior=class_prior,
                    )
                    classifier.fit(x_train, y[train_idx])
                    predictions = classifier.predict(x_valid)
                    scores = calculate_metrics(y[valid_idx], predictions)

                    result_rows.append(
                        {
                            "target": target,
                            "fold": fold,
                            "alpha": float(alpha),
                            "prior_mode": prior_mode,
                            "fit_prior": fit_prior,
                            "n_train": len(train_idx),
                            "n_validation": len(valid_idx),
                            "n_features": x_train.shape[1],
                            **scores,
                        }
                    )

                    if alpha == ALPHAS[0] and prior_mode == PRIOR_MODES[0]:
                        # Placeholder; best reports are generated after selection.
                        pass

            print(
                f"{target} | fold {fold}/{N_FOLDS}: "
                f"{total_configs} configurations evaluated."
            )

    fold_results = pd.DataFrame(result_rows)
    fold_results.to_csv(RESULTS_DIR / "cv_fold_results_all.csv", index=False)

    for target in TARGETS:
        fold_results.loc[fold_results["target"] == target].to_csv(
            RESULTS_DIR / f"cv_fold_results_{target}.csv", index=False
        )

    pd.DataFrame(fold_alignment_rows).to_csv(
        VALIDATION_DIR / "fold_alignment_checks.csv", index=False
    )
    pd.DataFrame(class_count_rows).to_csv(
        VALIDATION_DIR / "class_counts_per_fold.csv", index=False
    )
    pd.DataFrame(nonnegative_rows).to_csv(
        VALIDATION_DIR / "non_negative_feature_checks.csv", index=False
    )

    # ---------------- Aggregate metrics and choose best configuration --------
    metric_names = (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    )
    group_columns = ("target", "alpha", "prior_mode", "fit_prior")

    summary = (
        fold_results.groupby(list(group_columns))[list(metric_names)]
        .agg(["mean", lambda values: values.std(ddof=0)])
    )
    summary.columns = [
        f"{metric}_{'mean' if stat == 'mean' else 'std'}"
        for metric, stat in summary.columns
    ]
    summary = summary.reset_index()

    fold_f1 = fold_results.groupby(list(group_columns))["macro_f1"]
    summary["macro_f1_min_fold"] = fold_f1.min().to_numpy()
    summary["macro_f1_max_fold"] = fold_f1.max().to_numpy()

    summary = summary.sort_values(
        ["target", "macro_f1_mean", "macro_f1_std", "alpha"],
        ascending=[True, False, True, True],
        kind="mergesort",
    )
    summary["rank_within_target"] = (
        summary.groupby("target").cumcount() + 1
    )
    summary.to_csv(RESULTS_DIR / "cv_summary_mean_std.csv", index=False)

    best = {}
    best_per_class_frames = {}

    for target in TARGETS:
        best_row = summary.loc[summary["target"] == target].iloc[0]
        selected_alpha = float(best_row["alpha"])
        selected_prior = str(best_row["prior_mode"])

        best[target] = {
            "alpha": selected_alpha,
            "prior_mode": selected_prior,
            "fit_prior": bool(best_row["fit_prior"]),
            "mean_accuracy": float(best_row["accuracy_mean"]),
            "std_accuracy": float(best_row["accuracy_std"]),
            "mean_macro_precision": float(best_row["macro_precision_mean"]),
            "std_macro_precision": float(best_row["macro_precision_std"]),
            "mean_macro_recall": float(best_row["macro_recall_mean"]),
            "std_macro_recall": float(best_row["macro_recall_std"]),
            "mean_macro_f1": float(best_row["macro_f1_mean"]),
            "std_macro_f1": float(best_row["macro_f1_std"]),
            "alpha_at_search_boundary": bool(
                selected_alpha == min(ALPHAS) or selected_alpha == max(ALPHAS)
            ),
        }

        reports = []
        y = data[target].astype(str).to_numpy()

        for fold in range(1, N_FOLDS + 1):
            train_idx, valid_idx = splits_by_target[target][fold]
            vectorizer, scaler, x_train, x_valid = build_fold_features(
                target, texts, numeric, train_idx, valid_idx
            )
            fit_prior, class_prior = make_class_prior(
                selected_prior, y[train_idx]
            )
            classifier = MultinomialNB(
                alpha=selected_alpha,
                fit_prior=fit_prior,
                class_prior=class_prior,
            )
            classifier.fit(x_train, y[train_idx])
            predictions = classifier.predict(x_valid)

            report = classification_report(
                y[valid_idx],
                predictions,
                output_dict=True,
                zero_division=0,
            )
            for label, values in report.items():
                if label in ("accuracy", "macro avg", "weighted avg"):
                    continue
                reports.append(
                    {
                        "class": label,
                        "fold": fold,
                        "precision": values["precision"],
                        "recall": values["recall"],
                        "f1": values["f1-score"],
                        "support": values["support"],
                    }
                )

        per_class = pd.DataFrame(reports)
        per_class_summary = (
            per_class.groupby("class")
            .agg(
                precision=("precision", "mean"),
                recall=("recall", "mean"),
                f1=("f1", "mean"),
                support_total=("support", "sum"),
            )
            .reset_index()
            .sort_values("support_total", ascending=False)
        )
        per_class_summary.to_csv(
            RESULTS_DIR / f"best_{target}_per_class_metrics.csv", index=False
        )
        best_per_class_frames[target] = per_class_summary

    # ---------------- Fit final training-only models and save ----------------
    for target in TARGETS:
        y = data[target].astype(str).to_numpy()
        all_indices = np.arange(len(data))

        vectorizer, scaler, x_all, _ = build_fold_features(
            target, texts, numeric, all_indices
        )
        assert_non_negative(x_all, f"{target} final training matrix")

        selected = best[target]
        fit_prior, class_prior = make_class_prior(
            selected["prior_mode"], y
        )
        final_model = MultinomialNB(
            alpha=selected["alpha"],
            fit_prior=fit_prior,
            class_prior=class_prior,
        )
        final_model.fit(x_all, y)

        bundle = {
            "algorithm": "MultinomialNB",
            "target": target,
            "vectorizer": vectorizer,
            "scaler": scaler,
            "model": final_model,
            "numeric_columns": list(NUM_COLS) if target == "priority" else [],
            "text_column": "processed_text",
            "hyperparameters": selected,
            "tfidf_parameters": {
                key: (str(value) if key == "dtype" else value)
                for key, value in TFIDF_PARAMS.items()
            },
            "training_rows": len(data),
            "note": (
                "Queue input: TF-IDF only. Priority input: TF-IDF followed by "
                "MinMax-scaled numeric features in the listed column order."
            ),
        }

        model_path = MODELS_DIR / f"best_{target}_multinomial_nb.joblib"
        joblib.dump(bundle, model_path)

        # Reload and compare predictions to validate serialization.
        reloaded = joblib.load(model_path)
        sample_size = min(200, len(data))
        x_sample = reloaded["vectorizer"].transform(texts[:sample_size])

        if reloaded["scaler"] is not None:
            scaled_sample = reloaded["scaler"].transform(numeric[:sample_size])
            x_sample = hstack(
                [x_sample, csr_matrix(scaled_sample, dtype=np.float32)],
                format="csr",
            )

        assert_non_negative(x_sample, f"{target} reloaded sample")
        original_predictions = final_model.predict(x_all[:sample_size])
        reloaded_predictions = reloaded["model"].predict(x_sample)

        if not np.array_equal(original_predictions, reloaded_predictions):
            raise AssertionError(
                f"{target}: reloaded model predictions differ from original."
            )

    # ---------------- Save parameters and validation metadata ----------------
    best_payload = {
        "algorithm": "sklearn.naive_bayes.MultinomialNB",
        "selection_metric": (
            "Highest mean Macro F1 across the 3 shared folds; ties are "
            "resolved by lower Macro F1 standard deviation, then lower alpha."
        ),
        "alpha_grid": list(ALPHAS),
        "prior_modes": {
            "empirical": "Training-fold class-frequency priors.",
            "uniform": "Equal prior probability for each class.",
            "sqrt": "Prior proportional to square root of training-fold class counts.",
        },
        "best_by_target": best,
        "tfidf_parameters": {
            key: (str(value) if key == "dtype" else value)
            for key, value in TFIDF_PARAMS.items()
        },
        "priority_numeric_features": list(NUM_COLS),
        "priority_scaler": "MinMaxScaler(feature_range=(0, 1), clip=True)",
        "cross_validation_folds": N_FOLDS,
        "test_data_used": False,
    }
    with open(
        RESULTS_DIR / "best_hyperparameters.json", "w", encoding="utf-8"
    ) as file:
        json.dump(best_payload, file, indent=2)

    validation = {
        "row_alignment_checks": alignment_checks,
        "rows": len(data),
        "target_class_counts": actual_classes,
        "folds_used": N_FOLDS,
        "group_overlap_total": 0,
        "index_overlap_total": 0,
        "validation_folds_cover_each_row_once": True,
        "all_feature_matrices_non_negative": True,
        "test_data_loaded": False,
        "previous_matrix_audit": audit,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "runtime_seconds": round(time.time() - start_time, 2),
    }
    with open(
        VALIDATION_DIR / "final_validation.json", "w", encoding="utf-8"
    ) as file:
        json.dump(validation, file, indent=2)

    # ---------------- Generate concise Markdown report ----------------------
    report_lines = [
        "# Model Three – Multinomial Naive Bayes",
        "",
        "## Methodology",
        "- Separate MultinomialNB classifiers for Queue and Priority.",
        f"- Training rows: {len(data):,}.",
        "- Existing shared group-aware 3-fold splits were reused unchanged.",
        "- TF-IDF was fitted on each training fold only.",
        "- Priority uses five numeric features scaled with MinMaxScaler(clip=True).",
        "- The test set was not loaded or used.",
        "- Hyperparameters were selected using mean Macro F1.",
        "",
        "## Best cross-validation results",
        "",
        "| Target | Alpha | Prior | Accuracy | Macro F1 | Macro F1 std |",
        "|---|---:|---|---:|---:|---:|",
    ]

    for target in TARGETS:
        selected = best[target]
        report_lines.append(
            f"| {target} | {selected['alpha']:g} | {selected['prior_mode']} | "
            f"{selected['mean_accuracy']:.4f} | "
            f"{selected['mean_macro_f1']:.4f} | "
            f"{selected['std_macro_f1']:.4f} |"
        )

    report_lines += [
        "",
        "## Per-class results",
        "",
    ]

    for target in TARGETS:
        report_lines += [
            f"### {target.title()}",
            "",
            "| Class | Precision | Recall | F1 | Validation support |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, row in best_per_class_frames[target].iterrows():
            report_lines.append(
                f"| {row['class']} | {row['precision']:.3f} | "
                f"{row['recall']:.3f} | {row['f1']:.3f} | "
                f"{int(row['support_total'])} |"
            )
        report_lines.append("")

    report_lines += [
        "## Limitations and interpretation",
        "- MultinomialNB assumes conditional independence between features.",
        "- TF-IDF values are not raw token counts; this is a practical text-classification "
        "adaptation, not a perfect match to the multinomial event model.",
        "- Appending scaled numeric features changes their contribution to the likelihood; "
        "their relative weight has not been separately optimized.",
        "- Only three folds are available, so standard deviation is descriptive, not a "
        "confidence interval.",
        "- Hyperparameters are selected and summarized on the same folds; the selected "
        "CV score may be mildly optimistic.",
        "- The test set must remain untouched until model selection is finalized.",
        "",
        "## Generated outputs",
        "- results/cv_fold_results_all.csv",
        "- results/cv_fold_results_queue.csv",
        "- results/cv_fold_results_priority.csv",
        "- results/cv_summary_mean_std.csv",
        "- results/best_hyperparameters.json",
        "- results/best_queue_per_class_metrics.csv",
        "- results/best_priority_per_class_metrics.csv",
        "- models/best_queue_multinomial_nb.joblib",
        "- models/best_priority_multinomial_nb.joblib",
        "- validation/fold_alignment_checks.csv",
        "- validation/class_counts_per_fold.csv",
        "- validation/non_negative_feature_checks.csv",
        "- validation/final_validation.json",
        "",
    ]

    (OUTPUT_DIR / "Model_Three_Report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print("\nBest configurations:")
    print(json.dumps(best, indent=2))
    print(
        f"\nSUCCESS. Outputs saved under {OUTPUT_DIR} "
        f"({validation['runtime_seconds']} seconds)."
    )

if __name__ == "__main__":
    main()