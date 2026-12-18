"""Train and verify the two SmartTicket Logistic Regression models on training data."""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SHARED = ROOT / "Models" / "Shared"
SAFA = ROOT / "Features" / "Safa"
REMAS = ROOT / "Features" / "Remas"
TRAIN = ROOT / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz"

TARGETS = ["queue", "priority"]
IDS = ["source_row_id", "group_id"]
NUMERIC = ["word_count", "char_count", "subject_length", "body_length", "has_subject"]
FOLDS = (1, 2, 3)
C_VALUES = [0.01, 0.1, 1.0, 10.0]
METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
LR = dict(solver="lbfgs", class_weight="balanced", max_iter=3000, tol=1e-4, random_state=42)

# Same bigram recipe as Feature Engineering/04_Feature_Integration_Raneem.py.
# Never supply a pre-fitted vocabulary, IDF or scaler.
TFIDF = dict(
    ngram_range=(1, 2), lowercase=False, token_pattern=r"\S+", min_df=2,
    max_df=0.95, sublinear_tf=True, norm="l2", smooth_idf=True, use_idf=True,
    stop_words=None, max_features=None, dtype=np.float32,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_inputs():
    data = pd.read_csv(TRAIN, usecols=IDS + ["processed_text"] + TARGETS)
    extra = pd.read_csv(REMAS / "extra_features_train.csv", usecols=IDS + NUMERIC)
    require(len(data) > 0 and data.source_row_id.is_unique, "Invalid training IDs")
    require(not data.isna().any().any(), "Missing training values")
    for col in ["processed_text"] + TARGETS:
        require(data[col].str.strip().ne("").all(), f"Empty {col}")
    for folder in (SHARED, SAFA, REMAS):
        reference = pd.read_csv(folder / "train_row_ids.csv", usecols=IDS)
        require(data[IDS].equals(reference[IDS]), f"Row order differs in {folder.name}")
    require(data[IDS].equals(extra[IDS]), "Numerical feature row order differs")
    numbers = extra[NUMERIC].to_numpy(dtype=float)
    require(np.isfinite(numbers).all() and (numbers >= 0).all(), "Invalid numeric data")
    require(extra.has_subject.isin([0, 1]).all(), "Invalid has_subject")
    print(f"Aligned {len(data)} tickets and {data.group_id.nunique()} groups.")
    return data, numbers


def read_splits(data):
    """Audit and return the original indices without reordering or splitting data."""
    summary = pd.read_csv(SHARED / "cv_split_summary.csv").set_index(["target", "fold"])
    expected = {f"fold_{i}_{part}" for i in FOLDS for part in ("train", "validation")}
    indices = np.arange(len(data))
    splits = {}
    for target in TARGETS:
        validation = []
        with np.load(SHARED / f"{target}_cv_splits.npz", allow_pickle=False) as saved:
            require(set(saved.files) == expected, f"{target}: unexpected split keys")
            for i in FOLDS:
                tr, va = saved[f"fold_{i}_train"], saved[f"fold_{i}_validation"]
                tag = f"{target} fold {i}"
                for rows in (tr, va):
                    require(rows.ndim == 1 and rows.dtype.kind in "iu" and rows.size,
                            f"{tag}: invalid index array")
                require(np.array_equal(np.sort(np.concatenate([tr, va])), indices),
                        f"{tag}: overlapping, missing, repeated or out-of-range rows")
                counts = summary.loc[(target, i)]
                require((len(tr), len(va)) == (counts.training_rows, counts.validation_rows),
                        f"{tag}: sizes differ from the shared summary")
                train, valid = data.iloc[tr], data.iloc[va]
                for col in IDS + ["processed_text"]:
                    require(set(train[col]).isdisjoint(valid[col]), f"{tag}: shared {col}")
                require(set(train[target]) == set(valid[target]), f"{tag}: missing classes")
                splits[target, i] = (tr, va)
                validation.append(va)
                print(f"{tag}: {len(tr)} training / {len(va)} validation, no overlap")
        require(np.array_equal(np.sort(np.concatenate(validation)), indices),
                f"{target}: each ticket must have one validation prediction per C")
    return splits


def combine(text_features, scaled):
    if scaled is None:
        return text_features
    return sparse.hstack([text_features, sparse.csr_matrix(scaled)], format="csr")


def fit_features(target, texts, numbers):
    """Only the rows passed to this function can influence fitted statistics."""
    vectorizer = TfidfVectorizer(**TFIDF)
    matrix = vectorizer.fit_transform(texts)
    scaler, scaled = None, None
    if target == "priority":
        scaler = StandardScaler()
        scaled = scaler.fit_transform(numbers)
        require(scaler.n_samples_seen_ == len(texts), "Scaler fit count mismatch")
        np.testing.assert_allclose(scaler.mean_, numbers.mean(axis=0))
        np.testing.assert_allclose(scaler.var_, numbers.var(axis=0))
    return combine(matrix, scaled), vectorizer, scaler


def transform_features(vectorizer, scaler, texts, numbers):
    scaled = scaler.transform(numbers) if scaler is not None else None
    return combine(vectorizer.transform(texts), scaled)


def train_model(C, matrix, labels):
    # Balanced weights use only the class counts in the labels passed to this fit.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return LogisticRegression(C=C, **LR).fit(matrix, labels)


def cross_validate(data, numbers, splits):
    texts = data.processed_text.to_numpy()
    rows, audit, diagnostics = [], [], []
    for (target, fold), (tr, va) in splits.items():
        y = data[target].to_numpy()
        # All C values share this fold's training-only transformation.
        Xtr, vec, scaler = fit_features(target, texts[tr], numbers[tr])
        Xva = transform_features(vec, scaler, texts[va], numbers[va])
        audit.append((target, fold, len(tr), len(va), Xtr.shape[1]))
        for C in C_VALUES:
            model = train_model(C, Xtr, y[tr])
            pred = model.predict(Xva)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y[va], pred, average="macro", zero_division=0
            )
            rows.append(dict(target=target, C=C, fold=fold,
                             accuracy=accuracy_score(y[va], pred),
                             macro_precision=precision, macro_recall=recall, macro_f1=f1))
            # Score the same fitted model on both partitions. Only validation ranks C.
            train_f1 = f1_score(y[tr], model.predict(Xtr), average="macro", zero_division=0)
            diagnostics.append(dict(target=target, C=C, fold=fold,
                                    train_macro_f1=train_f1, validation_macro_f1=f1,
                                    gap_pp=100 * (train_f1 - f1)))
            print(f"{target} fold {fold} C={C:g} iterations={model.n_iter_.max()} "
                  f"macro F1={f1:.6f}", flush=True)
    return pd.DataFrame(rows), audit, pd.DataFrame(diagnostics)


def summarize(scores):
    grouped = scores.groupby(["target", "C"])[METRICS]
    # Population standard deviation, matching the Model Two comparison files.
    stats = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std"))
    order = [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std")]
    summary = stats[order].reset_index()
    best = {}
    for target in TARGETS:
        ranked = summary[summary.target == target].sort_values(
            ["macro_f1_mean", "macro_f1_std", "C"], ascending=[False, True, True]
        )
        top = ranked.iloc[0]
        best[target] = dict(C=float(top.C), mean_macro_f1=float(top.macro_f1_mean),
                            std_macro_f1=float(top.macro_f1_std))
    return summary, best


def refit_and_verify(data, numbers, best, artifacts):
    """Read the reference training matrices only after both C values are fixed."""
    config = json.loads((SAFA / "selected_feature_config.json").read_text(encoding="utf-8"))
    texts = data.processed_text.to_numpy()
    checks = {}
    for target in TARGETS:
        X, vec, scaler = fit_features(target, texts, numbers)
        cols = NUMERIC if target == "priority" else []
        spec = config[target]
        require(spec["ngram_range"] == [1, 2] and spec["chi2_k"] is None
                and spec["use_numeric"] == bool(cols), f"{target}: different feature recipe")
        require(vec.get_feature_names_out().tolist() + cols == spec["feature_names"],
                f"{target}: mismatched column order")
        reference = sparse.load_npz(SAFA / f"{target}_train_features.npz")
        require(X.shape == reference.shape == tuple(spec["final_train_shape"]),
                f"{target}: training dimensions differ")
        difference = float(abs(X - reference).max())
        require(difference <= 1e-6, f"{target}: feature mismatch {difference}")
        model = train_model(best[target]["C"], X, data[target].to_numpy())
        path = artifacts / f"best_{target}_logistic_regression.joblib"
        # Use the vectorizer/scaler/model bundle format already used by this project.
        joblib.dump(dict(target=target, vectorizer=vec, scaler=scaler, model=model,
                         numeric_columns=cols), path, compress=3)
        saved = joblib.load(path)
        restored = transform_features(saved["vectorizer"], saved["scaler"], texts, numbers)
        np.testing.assert_array_equal(model.predict(X), saved["model"].predict(restored))
        checks[target] = (X.shape[1], difference)
        print(f"Verified {path.name}: {X.shape}, max feature difference {difference:.3g}")
    return checks


def overfitting_section(diagnostics, best):
    """Compare paired fold scores without involving either final model."""
    lines = [
        "## Overfitting analysis", "",
        "For each fold, we scored the same fitted model on its training tickets and on "
        "tickets from unseen validation groups. The gap is training Macro F1 minus "
        "validation Macro F1 in percentage points. Each row averages the three folds. "
        "Bold C values mark the selections based on validation Macro F1.", "",
        "| Target | C | Training Macro F1 | Validation Macro F1 | Gap (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    notes = []
    positive_in_every_fold = True
    for target in TARGETS:
        rows = diagnostics[diagnostics.target == target]
        means = rows.groupby("C")[["train_macro_f1", "validation_macro_f1", "gap_pp"]].mean()
        chosen = best[target]["C"]
        for C, row in means.iterrows():
            label = f"**{C:g}**" if C == chosen else f"{C:g}"
            lines.append(f"| {target} | {label} | {row.train_macro_f1:.2%} | "
                         f"{row.validation_macro_f1:.2%} | {row.gap_pp:+.2f} |")
        gaps = rows.loc[rows.C == chosen, "gap_pp"]
        positive_in_every_fold &= bool((gaps > 0).all())
        low, high = means.index[-2:]
        change = 100 * (means.loc[high] - means.loc[low])
        notes.append(f"- **{target.title()}** at C = {chosen:g} had fold gaps from "
                     f"{gaps.min():+.2f} to {gaps.max():+.2f} points. Raising C from "
                     f"{low:g} to {high:g} changed training Macro F1 by "
                     f"{change.train_macro_f1:+.2f} points and validation Macro F1 by "
                     f"{change.validation_macro_f1:+.2f} points.")

    lines += [""] + notes + [""]
    if positive_in_every_fold:
        lines += [
            "Both selected models scored higher on training tickets in every fold. "
            "This pattern is consistent with overfitting. Training scores overstate "
            "performance on unseen ticket groups. "
            "Sparse bigrams may capture wording specific to individual groups, although "
            "these scores alone cannot establish the cause.", "",
        ]
    lines += [
        "Larger C weakens L2 regularization. We used the gaps for diagnosis only. "
        "Model comparison uses validation scores. The test set remains reserved "
        "for final evaluation.", "",
        "[Training and validation scores for every fold](../results/overfitting_by_fold.csv)", "",
    ]
    return lines


def write_report(data, summary, best, audit, checks, diagnostics):
    lines = [
        "# Model One | Logistic Regression", "",
        f"Training included {len(data):,} tickets from {data.group_id.nunique():,} groups. "
        "Each target used its own three saved group-aware folds from `Models/Shared`. "
        "Only validation scores guided tuning. This training run used no test data.", "",
        "## Selected settings", "",
        "| Target | Classes | C | Accuracy | Macro precision | Macro recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target in TARGETS:
        C = best[target]["C"]
        row = summary[(summary.target == target) & (summary.C == C)].iloc[0]
        cells = [f"{row[m + '_mean']:.4f} ± {row[m + '_std']:.4f}" for m in METRICS]
        lines.append(f"| {target} | {data[target].nunique()} | {C:g} | " + " | ".join(cells) + " |")
    lines += [
        "", "Values are unweighted fold means ± population standard deviations (ddof = 0). "
        "Precision, recall and F1 give each class equal weight. Undefined scores use zero.", "",
        f"We tested C in {C_VALUES} with L2 regularization, lbfgs, a tolerance of 0.0001 "
        "and a limit of 3,000 iterations. We selected the highest mean Macro F1 separately "
        "for each target. Ties favor lower Macro F1 standard deviation, then smaller C.", "",
        *overfitting_section(diagnostics, best),
        "## Features and class imbalance", "",
        "Each fold learned its vocabulary and IDF from training rows of `processed_text` only. "
        "Both models use the project's bigram configuration (unigrams and bigrams, "
        "min_df = 2, max_df = 0.95, sublinear TF and L2 normalization). "
        "Queue uses only text. Priority appends five features from "
        "`Features/Remas/extra_features_train.csv` in this order.", "",
        ", ".join(f"`{name}`" for name in NUMERIC) + ".", "",
        "For Priority, StandardScaler learned means and variances from each training fold. "
        "Validation used only transform. No resampling was performed. "
        "With `class_weight='balanced'`, each class received a weight of "
        "n_samples / (n_classes × class_count), recomputed from the labels of each fit. "
        "This reduces majority-class influence without changing validation frequencies. "
        "All candidates used balancing, so the scores do not isolate its effect.", "",
        "## Fold checks", "",
        "Training IDs and group order matched the Shared, Safa and Remas row lists and the "
        "numeric CSV. Each pair partitioned all rows with zero shared source IDs, groups or "
        "exact processed texts. Each ticket appeared in validation once per target. "
        "All classes occurred on both sides of every fold.", "",
        "| Target | Fold | Train rows | Validation rows | Features |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(f"| {target} | {i} | {nt:,} | {nv:,} | {width:,} |"
                 for target, i, nt, nv, width in audit)
    lines += [
        "", "## Final training and verification", "",
        "After selection, each transformation and classifier was refitted on all training "
        "rows. The two reference training matrices from `Features/Safa` were used only "
        "for verification. Feature order matched `selected_feature_config.json`.", "",
    ]
    for target, (width, error) in checks.items():
        lines.append(f"- {target} used {width:,} features. Maximum absolute difference "
                     f"from the reference matrix was {error:.3g}.")
    lines += [
        "", "Both saved bundles reproduced all training-row predictions after reloading. "
        "This check verifies serialization only.", "",
        "See [fold results](../results/cv_fold_results.csv), "
        "[all settings](../results/cv_metrics_by_C.csv) and "
        "[selected hyperparameters](../results/best_hyperparameters.json).", "",
    ]
    (OUT / "reports" / "Model_One_Report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    data, numbers = read_inputs()
    splits = read_splits(data)
    scores, audit, diagnostics = cross_validate(data, numbers, splits)
    summary, best = summarize(scores)
    for folder in ("results", "artifacts", "reports"):
        (OUT / folder).mkdir(exist_ok=True)
    checks = refit_and_verify(data, numbers, best, OUT / "artifacts")
    results = OUT / "results"
    scores.to_csv(results / "cv_fold_results.csv", index=False)
    summary.to_csv(results / "cv_metrics_by_C.csv", index=False)
    diagnostics.to_csv(results / "overfitting_by_fold.csv", index=False)
    params = dict(
        algorithm="LogisticRegression", **LR, penalty="l2", C_values=C_VALUES,
        best_by_target=best, tfidf_parameters={**TFIDF, "dtype": "float32"},
        numeric_features=NUMERIC, numeric_target="priority", scaler="StandardScaler",
        cv_folds=len(FOLDS), selection_metric="mean_macro_f1", std_ddof=0,
        test_data_used=False,
    )
    (results / "best_hyperparameters.json").write_text(
        json.dumps(params, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_report(data, summary, best, audit, checks, diagnostics)
    print(summary.to_string(index=False))
    print("Selected settings:", best)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
