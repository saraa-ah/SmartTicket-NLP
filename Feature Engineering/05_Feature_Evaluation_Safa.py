# SmartTicket-NLP
# Task 5 - Feature Evaluation & Final Preparation

from pathlib import Path
import pandas as pd
import numpy as np

# Project paths
ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "Rerun_Results/Data/Processed/train_Hadeel_english_corrected.csv.gz"
TEST_PATH = ROOT / "Rerun_Results/Data/Processed/test_Hadeel_model_ready.csv"

OUTPUT_DIR = ROOT / "Rerun_Results/Features/Safa"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# Validate dataset sizes
assert len(train) == 15497, "Invalid training size"
assert len(test) == 3873, "Invalid testing size"

print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Dataset size validation: PASS")
# Validate required columns
required_columns = [
    "source_row_id",
    "group_id",
    "label_conflict_group",
    "processed_text",
    "queue",
    "priority"
]

for df in [train, test]:
    assert set(required_columns).issubset(df.columns)
    assert df["source_row_id"].is_unique
    assert df[required_columns].notna().all().all()
    assert df["processed_text"].str.strip().ne("").all()

# Check train/test overlap
assert set(train["source_row_id"]).isdisjoint(
    test["source_row_id"]
)

assert set(train["group_id"]).isdisjoint(
    test["group_id"]
)

print("Required columns: PASS")
print("Unique ticket IDs: PASS")
print("Missing values check: PASS")
print("Non-empty processed text: PASS")
print("Train/Test ID overlap: PASS")
print("Train/Test group overlap: PASS")
# Load previous numerical features
REMAS_DIR = ROOT / "Rerun_Results/Features/Remas"

train_extra = pd.read_csv(
    REMAS_DIR / "extra_features_train.csv"
)

test_extra = pd.read_csv(
    REMAS_DIR / "extra_features_test.csv"
)

NUMERIC_FEATURES = [
    "word_count",
    "char_count",
    "subject_length",
    "body_length",
    "has_subject"
]

# Validate numerical features and row alignment
for df, extra in [(train, train_extra),
                  (test, test_extra)]:

    assert len(df) == len(extra)

    for col in ["source_row_id", "group_id"]:
        assert df[col].astype(str).equals(
            extra[col].astype(str)
        )

    assert set(NUMERIC_FEATURES).issubset(extra.columns)

    values = extra[NUMERIC_FEATURES].to_numpy(dtype=float)

    assert np.isfinite(values).all()
    assert (values >= 0).all()
    assert extra["has_subject"].isin([0, 1]).all()

print("Numerical feature rows: PASS")
print("Row alignment: PASS")
print("Numerical feature columns: PASS")
print("Finite numerical values: PASS")
print("Non-negative numerical values: PASS")
print("Binary has_subject: PASS")
# Validate Task 4 scaling and integrated matrices
import joblib
from scipy import sparse

scaler = joblib.load(
    REMAS_DIR / "numerical_scaler.joblib"
)

train_values = train_extra[NUMERIC_FEATURES].to_numpy(dtype=float)
test_values = test_extra[NUMERIC_FEATURES].to_numpy(dtype=float)

# Verify scaler parameters
assert np.allclose(scaler.mean_, train_values.mean(axis=0))
assert np.allclose(scaler.var_, train_values.var(axis=0))
assert scaler.n_samples_seen_ == len(train)

scaled_train = scaler.transform(train_extra[NUMERIC_FEATURES])
scaled_test = scaler.transform(test_extra[NUMERIC_FEATURES])

assert np.isfinite(scaled_train).all()
assert np.isfinite(scaled_test).all()

print("Scaler parameters: PASS")
print("Scaled numerical values: PASS")

# Validate integrated matrices
for name, features in [
    ("unigram", 3064),
    ("bigram", 47718)
]:
    for split, rows, scaled in [
        ("train", len(train), scaled_train),
        ("test", len(test), scaled_test)
    ]:
        matrix = sparse.load_npz(
            REMAS_DIR / f"{name}_integrated_{split}.npz"
        )

        assert matrix.shape == (rows, features)
        assert sparse.isspmatrix_csr(matrix)
        assert np.isfinite(matrix.data).all()

        assert np.allclose(
            matrix[:, -5:].toarray(),
            scaled
        )

        print(f"{name} {split}: PASS")

print("Feature integration validation: PASS")
# Review Task 4 independent verification
verification = pd.read_csv(
    REMAS_DIR / "task2_verification.csv"
)

assert len(verification) == 8

print("\nTask 2 vs Task 4 verification:")
print(verification[
    [
        "target",
        "config_id",
        "mean_difference",
        "comparison_status"
    ]
].to_string(index=False))

print("\nVerification status counts:")
print(verification["comparison_status"].value_counts())
# Experimental configurations
EXPERIMENTS = {
    "A": ((1, 1), None, False),
    "B": ((1, 1), None, True),
    "C": ((1, 2), None, False),
    "D": ((1, 2), None, True),
    "E": ((1, 2), 3000, False),
    "F": ((1, 2), 3000, True),
    "G": ((1, 2), 10000, False),
    "H": ((1, 2), 10000, True),
    "I": (None, None, True)
}

TARGETS = ["queue", "priority"]

CV_PARAMS = {
    "n_splits": 3,
    "shuffle": True,
    "random_state": 42
}

CLASSIFIER_PARAMS = {
    "loss": "hinge",
    "alpha": 0.0001,
    "max_iter": 1000,
    "tol": 0.001,
    "random_state": 42
}

print("\nExperiments configured:", len(EXPERIMENTS))
print("Targets:", TARGETS)
print("CV folds:", CV_PARAMS["n_splits"])
# Group-aware Cross-Validation
from sklearn.model_selection import StratifiedGroupKFold

folds_by_target = {}

for target in TARGETS:

    splitter = StratifiedGroupKFold(**CV_PARAMS)

    y = train[target].to_numpy()
    groups = train["group_id"].to_numpy()

    folds = list(splitter.split(
        np.zeros(len(train), dtype=np.int8),
        y,
        groups
    ))

    validation_indices = []

    print(f"\nTarget: {target}")

    for fold, (tr, va) in enumerate(folds, start=1):

        assert set(groups[tr]).isdisjoint(groups[va])
        assert set(tr).isdisjoint(va)
        assert len(tr) + len(va) == len(train)

        validation_indices.extend(va.tolist())

        print(f"Fold {fold}:")
        print(f"  Training rows: {len(tr)}")
        print(f"  Validation rows: {len(va)}")
        print("  Group overlap check: PASS")

    assert sorted(validation_indices) == list(range(len(train)))

    folds_by_target[target] = folds

    print("Validation coverage: PASS")

print("\nCross-Validation integrity: PASS")
# Reuse Task 4 feature pipeline
import importlib
import sys

sys.path.insert(0, str(ROOT / "Feature Engineering"))

task4 = importlib.import_module(
    "04_Feature_Integration"
)

build_reusable_feature_pipeline = (
    task4.build_reusable_feature_pipeline
)

TFIDF_BASE_PARAMS = task4.TFIDF_BASE_PARAMS.copy()

# Prepare aligned training features
X_train = pd.concat(
    [
        train[["processed_text"]].reset_index(drop=True),
        train_extra[NUMERIC_FEATURES].reset_index(drop=True)
    ],
    axis=1
)

assert X_train.shape == (15497, 6)

print("\nTask 4 pipeline imported: PASS")
print("Training input shape:", X_train.shape)
print("Feature columns:", X_train.columns.tolist())
# Adapt Task 4 pipeline for all experiments
from sklearn.pipeline import Pipeline, FeatureUnion

def build_feature_pipeline(experiment):

    ngram_range, chi2_k, use_numeric = EXPERIMENTS[experiment]

    base_pipeline = build_reusable_feature_pipeline(
        ngram_range=ngram_range or (1, 1),
        chi2_k=chi2_k
    )

    branches = dict(
        base_pipeline.named_steps["features"].transformer_list
    )

    selected_branches = []

    if ngram_range is not None:
        selected_branches.append(
            ("text_features", branches["text_features"])
        )

    if use_numeric:
        selected_branches.append(
            ("numeric_features", branches["numeric_features"])
        )

    return Pipeline([
        ("features", FeatureUnion(selected_branches))
    ])


# Verify all experiment configurations
print("\nFeature pipeline configurations:")

for experiment in EXPERIMENTS:

    pipeline = build_feature_pipeline(experiment)

    branches = [
        name for name, transformer
        in pipeline.named_steps["features"].transformer_list
    ]

    print(f"Experiment {experiment}: {branches}")
# Feature Evaluation Experiments
import time

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

fold_results = []

for target in TARGETS:

    y = train[target].to_numpy()

    for experiment in EXPERIMENTS:

        print(f"\nTarget: {target} | Experiment: {experiment}",
              flush=True)

        for fold, (tr, va) in enumerate(
            folds_by_target[target], start=1
        ):

            pipeline = build_feature_pipeline(experiment)

            start = time.perf_counter()

            # Fit on training fold only
            X_tr = pipeline.fit_transform(
                X_train.iloc[tr], y[tr]
            )

            X_tr = sparse.csr_matrix(X_tr)

            assert np.isfinite(X_tr.data).all()

            classifier = SGDClassifier(
                **CLASSIFIER_PARAMS
            )

            classifier.fit(X_tr, y[tr])

            training_time = time.perf_counter() - start

            # Transform validation fold only
            X_va = pipeline.transform(
                X_train.iloc[va]
            )

            X_va = sparse.csr_matrix(X_va)

            assert np.isfinite(X_va.data).all()
            assert X_tr.shape[1] == X_va.shape[1]
            assert X_tr.shape[0] == len(tr)
            assert X_va.shape[0] == len(va)

            predictions = classifier.predict(X_va)

            matrix_sparsity = 1 - (
                X_tr.count_nonzero() /
                (X_tr.shape[0] * X_tr.shape[1])
            )

            memory_mb = (
                X_tr.data.nbytes +
                X_tr.indices.nbytes +
                X_tr.indptr.nbytes
            ) / (1024 ** 2)

            result = {
                "target": target,
                "experiment": experiment,
                "fold": fold,
                "accuracy": accuracy_score(
                    y[va], predictions
                ),
                "macro_precision": precision_score(
                    y[va], predictions,
                    average="macro", zero_division=0
                ),
                "macro_recall": recall_score(
                    y[va], predictions,
                    average="macro", zero_division=0
                ),
                "macro_f1": f1_score(
                    y[va], predictions,
                    average="macro", zero_division=0
                ),
                "weighted_f1": f1_score(
                    y[va], predictions,
                    average="weighted", zero_division=0
                ),
                "training_time": training_time,
                "n_features": X_tr.shape[1],
                "matrix_sparsity": matrix_sparsity,
                "memory_mb": memory_mb
            }

            fold_results.append(result)

            print(
                f"Fold {fold} | "
                f"Macro F1: {result['macro_f1']:.4f} | "
                f"Features: {result['n_features']} | "
                f"Time: {training_time:.2f}s",
                flush=True
            )

# Save actual fold results
fold_df = pd.DataFrame(fold_results)

assert len(fold_df) == 54

fold_df.to_csv(
    OUTPUT_DIR / "cv_fold_results.csv",
    index=False
)

print("\nTotal completed evaluations:", len(fold_df))
print("Fold results saved successfully.")
# Summarize cross-validation results

summary_df = fold_df.groupby(
    ["target", "experiment"],
    as_index=False
).agg(
    mean_accuracy=("accuracy", "mean"),
    mean_macro_precision=("macro_precision", "mean"),
    mean_macro_recall=("macro_recall", "mean"),
    mean_macro_f1=("macro_f1", "mean"),
    mean_weighted_f1=("weighted_f1", "mean"),
    std_macro_f1=("macro_f1", lambda x: np.std(x, ddof=0)),
    mean_training_time=("training_time", "mean"),
    mean_n_features=("n_features", "mean"),
    mean_sparsity=("matrix_sparsity", "mean"),
    mean_memory_mb=("memory_mb", "mean")
)

assert len(summary_df) == 18

summary_df.to_csv(
    OUTPUT_DIR / "cv_summary.csv",
    index=False
)

for target in TARGETS:

    print(f"\n{target.upper()} SUMMARY")

    results = summary_df[
        summary_df["target"] == target
    ].sort_values("mean_macro_f1", ascending=False)

    print(results.to_string(index=False))

print("\nCV summary saved successfully.")
# Ablation Study

comparisons = [
    ("Bigrams impact", "A", "C"),
    ("Numerical impact on Unigrams", "A", "B"),
    ("Numerical impact on Bigrams", "C", "D"),
    ("Chi-square 3000 impact", "C", "E"),
    ("Chi-square 10000 impact", "C", "G"),
    ("Numerical impact on Chi2 3000", "E", "F"),
    ("Numerical impact on Chi2 10000", "G", "H"),
    ("Feature reduction 10000 to 3000", "G", "E"),
    ("Feature reduction with numerical", "H", "F"),
    ("Numerical only vs Unigrams", "I", "A"),
    ("Numerical only vs Full TF-IDF", "I", "C")
]

ablation_results = []

for target in TARGETS:

    for name, before, after in comparisons:

        first = fold_df[
            (fold_df["target"] == target) &
            (fold_df["experiment"] == before)
        ].sort_values("fold")

        second = fold_df[
            (fold_df["target"] == target) &
            (fold_df["experiment"] == after)
        ].sort_values("fold")

        assert len(first) == len(second) == 3

        assert np.array_equal(
            first["fold"].to_numpy(),
            second["fold"].to_numpy()
        )

        differences = (
            second["macro_f1"].to_numpy() -
            first["macro_f1"].to_numpy()
        )

        mean_difference = differences.mean()

        ablation_results.append({
            "target": target,
            "comparison": name,
            "before": before,
            "after": after,
            "before_macro_f1": first["macro_f1"].mean(),
            "after_macro_f1": second["macro_f1"].mean(),
            "macro_f1_difference": mean_difference,
            "difference_percentage_points": mean_difference * 100,
            "fold_1_difference": differences[0],
            "fold_2_difference": differences[1],
            "fold_3_difference": differences[2],
            "std_difference": np.std(differences, ddof=0),
            "improved_folds": int((differences > 0).sum()),
            "declined_folds": int((differences < 0).sum()),
            "feature_count_difference": (
                second["n_features"].mean() -
                first["n_features"].mean()
            ),
            "training_time_difference": (
                second["training_time"].mean() -
                first["training_time"].mean()
            ),
            "memory_difference_mb": (
                second["memory_mb"].mean() -
                first["memory_mb"].mean()
            )
        })

ablation_df = pd.DataFrame(ablation_results)

assert len(ablation_df) == 22

ablation_df.to_csv(
    OUTPUT_DIR / "ablation_results.csv",
    index=False
)

print("\nABLATION STUDY RESULTS")

print(ablation_df[[
    "target",
    "comparison",
    "difference_percentage_points",
    "improved_folds",
    "declined_folds"
]].to_string(index=False))

print("\nAblation results saved successfully.")
# Visualization
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Queue and Priority comparisons
for target in TARGETS:

    data = summary_df[
        summary_df["target"] == target
    ].sort_values("experiment")

    plt.figure(figsize=(10, 6))

    plt.bar(
        data["experiment"],
        data["mean_macro_f1"],
        yerr=data["std_macro_f1"],
        capsize=4
    )

    plt.title(f"{target.title()} Feature Configuration Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("Mean Macro F1")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{target}_feature_comparison.png",
        dpi=300
    )

    plt.close()


# Comparative metric plots
metrics = [
    ("mean_macro_f1", "Macro F1 Comparison"),
    ("mean_n_features", "Feature Count Comparison"),
    ("mean_training_time", "Training Time Comparison")
]

for metric, title in metrics:

    data = summary_df.pivot(
        index="experiment",
        columns="target",
        values=metric
    )

    ax = data.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(title)
    ax.set_xlabel("Experiment")
    ax.set_ylabel(metric)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{metric}_comparison.png",
        dpi=300
    )

    plt.close()


# Numerical Features and Feature Selection impact
impact_types = {
    "numerical_features_impact": [
        "Numerical impact on Unigrams",
        "Numerical impact on Bigrams",
        "Numerical impact on Chi2 3000",
        "Numerical impact on Chi2 10000"
    ],
    "feature_selection_impact": [
        "Chi-square 3000 impact",
        "Chi-square 10000 impact",
        "Feature reduction 10000 to 3000"
    ]
}

for name, selected in impact_types.items():

    data = ablation_df[
        ablation_df["comparison"].isin(selected)
    ]

    table = data.pivot(
        index="comparison",
        columns="target",
        values="difference_percentage_points"
    )

    ax = table.plot(
        kind="barh",
        figsize=(11, 6)
    )

    ax.axvline(0, color="black")
    ax.set_title(name.replace("_", " ").title())
    ax.set_xlabel("Macro F1 change (percentage points)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{name}.png", dpi=300)
    plt.close()


# Performance vs Feature Dimensionality
plt.figure(figsize=(10, 6))

for target in TARGETS:

    data = summary_df[
        summary_df["target"] == target
    ]

    plt.scatter(
        data["mean_n_features"],
        data["mean_macro_f1"],
        label=target
    )

    for _, row in data.iterrows():

        plt.annotate(
            row["experiment"],
            (row["mean_n_features"], row["mean_macro_f1"])
        )

plt.xscale("log")
plt.xlabel("Number of Features (log scale)")
plt.ylabel("Mean Macro F1")
plt.title("Performance vs Feature Dimensionality")
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "performance_vs_dimensionality.png",
    dpi=300
)

plt.close()

print("\nVisualization completed.")
print("Generated plots:")

for path in sorted(PLOTS_DIR.glob("*.png")):
    print(path.name)
# Select final feature configurations
import json

selected_configs = {}

for target in TARGETS:

    results = summary_df[
        summary_df["target"] == target
    ]

    best = results.sort_values(
        [
            "mean_macro_f1",
            "std_macro_f1",
            "mean_memory_mb"
        ],
        ascending=[False, True, True]
    ).iloc[0]

    experiment = best["experiment"]

    ngram_range, chi2_k, use_numeric = (
        EXPERIMENTS[experiment]
    )

    selected_configs[target] = {
        "experiment": experiment,
        "ngram_range": ngram_range,
        "chi2_k": chi2_k,
        "use_numeric": use_numeric,
        "mean_macro_f1": float(best["mean_macro_f1"]),
        "std_macro_f1": float(best["std_macro_f1"]),
        "mean_n_features": float(best["mean_n_features"]),
        "mean_accuracy": float(best["mean_accuracy"]),
        "mean_training_time": float(best["mean_training_time"]),
        "mean_memory_mb": float(best["mean_memory_mb"]),
        "mean_sparsity": float(best["mean_sparsity"]),
        "selection_scope": "SGD hinge baseline experiments",
        "selection_rule": "Macro F1 first; stability and memory as tie-breakers"
    }

with open(
    OUTPUT_DIR / "selected_feature_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        selected_configs,
        file,
        indent=4
    )

print("\nSELECTED FEATURE CONFIGURATIONS")

for target, config in selected_configs.items():

    print(f"{target}: Experiment {config['experiment']}")
    print(f"Macro F1: {config['mean_macro_f1']:.6f}")

print("\nSelected configurations saved successfully.")
# Final Feature Preparation

X_test = pd.concat(
    [
        test[["processed_text"]].reset_index(drop=True),
        test_extra[NUMERIC_FEATURES].reset_index(drop=True)
    ],
    axis=1
)

assert X_test.shape == (3873, 6)
assert X_train.columns.equals(X_test.columns)

for target in TARGETS:

    config = selected_configs[target]
    experiment = config["experiment"]

    pipeline = build_feature_pipeline(experiment)

    # Learn from full training data only
    final_train = sparse.csr_matrix(
        pipeline.fit_transform(
            X_train,
            train[target].to_numpy()
        )
    )

    # Transform test without fitting
    final_test = sparse.csr_matrix(
        pipeline.transform(X_test)
    )

    assert final_train.shape[0] == len(train)
    assert final_test.shape[0] == len(test)
    assert final_train.shape[1] == final_test.shape[1]

    assert np.isfinite(final_train.data).all()
    assert np.isfinite(final_test.data).all()

    # Extract feature names in correct order
    feature_names = []

    for name, branch in (
        pipeline.named_steps["features"].transformer_list
    ):

        if name == "text_features":

            names = branch.named_steps[
                "tfidf"
            ].get_feature_names_out()

            if "chi2" in branch.named_steps:
                names = names[
                    branch.named_steps["chi2"].get_support()
                ]

            feature_names.extend(names.tolist())

        elif name == "numeric_features":

            feature_names.extend(NUMERIC_FEATURES)

    assert len(feature_names) == final_train.shape[1]

    # Save final sparse matrices
    sparse.save_npz(
        OUTPUT_DIR / f"{target}_train_features.npz",
        final_train
    )

    sparse.save_npz(
        OUTPUT_DIR / f"{target}_test_features.npz",
        final_test
    )

    # Save fitted feature pipeline
    joblib.dump(
        pipeline,
        OUTPUT_DIR / f"{target}_feature_pipeline.joblib"
    )

    # Preserve feature names and order in configuration
    config["feature_names"] = feature_names
    config["final_train_shape"] = list(final_train.shape)
    config["final_test_shape"] = list(final_test.shape)

    print(f"\n{target.upper()} FINAL FEATURES")
    print("Training shape:", final_train.shape)
    print("Testing shape:", final_test.shape)
    print("Feature names:", len(feature_names))
    print("Final feature preparation: PASS")


# Save row identifiers
for split, df in [
    ("train", train),
    ("test", test)
]:

    df[
        ["source_row_id", "group_id"]
    ].to_csv(
        OUTPUT_DIR / f"{split}_row_ids.csv",
        index=False
    )


# Update configuration with final dimensions and names
with open(
    OUTPUT_DIR / "selected_feature_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(selected_configs, file, indent=4)

print("\nFinal feature files saved successfully.")
# Final Feature Engineering Validation

final_checks = []


def final_check(name, condition):

    passed = bool(condition)

    final_checks.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    print(f"{name}: {'PASS' if passed else 'FAIL'}")

    assert passed, name


def matrices_equal(first, second):

    if first.shape != second.shape:
        return False

    difference = (first - second).tocsr()

    return (
        difference.nnz == 0 or
        np.max(np.abs(difference.data)) <= 1e-6
    )


print("\nFINAL VALIDATION")

for target in TARGETS:

    print(f"\nValidating {target.upper()}")

    config = selected_configs[target]

    loaded_pipeline = joblib.load(
        OUTPUT_DIR / f"{target}_feature_pipeline.joblib"
    )

    final_check(
        f"{target} pipeline reload",
        loaded_pipeline is not None
    )

    for split, data, source in [
        ("train", X_train, train),
        ("test", X_test, test)
    ]:

        saved_matrix = sparse.load_npz(
            OUTPUT_DIR / f"{target}_{split}_features.npz"
        )

        rebuilt_matrix = sparse.csr_matrix(
            loaded_pipeline.transform(data)
        )

        final_check(
            f"{target} {split} row count",
            saved_matrix.shape[0] == len(source)
        )

        final_check(
            f"{target} {split} feature count",
            saved_matrix.shape[1] ==
            len(config["feature_names"])
        )

        final_check(
            f"{target} {split} CSR format",
            sparse.isspmatrix_csr(saved_matrix)
        )

        final_check(
            f"{target} {split} finite values",
            np.isfinite(saved_matrix.data).all()
        )

        final_check(
            f"{target} {split} saved dimensions",
            list(saved_matrix.shape) ==
            config[f"final_{split}_shape"]
        )

        final_check(
            f"{target} {split} transformation reproducibility",
            matrices_equal(saved_matrix, rebuilt_matrix)
        )


# Verify saved row identifiers
for split, source in [
    ("train", train),
    ("test", test)
]:

    saved_ids = pd.read_csv(
        OUTPUT_DIR / f"{split}_row_ids.csv"
    )

    for col in ["source_row_id", "group_id"]:

        final_check(
            f"{split} {col} alignment",
            source[col].astype(str).equals(
                saved_ids[col].astype(str)
            )
        )


final_validation_df = pd.DataFrame(final_checks)

print("\nFINAL VALIDATION SUMMARY")

print("Total checks:", len(final_validation_df))

print(
    "Passed:",
    (final_validation_df["status"] == "PASS").sum()
)

print(
    "Failed:",
    (final_validation_df["status"] == "FAIL").sum()
)
# Compare Task 5 results with Task 4

config_mapping = {
    "unigram_no_fs": "A",
    "bigram_no_fs": "C",
    "bigram_chi2_3000": "E",
    "bigram_chi2_10000": "G"
}

print("\nTask 4 verification columns:")
print(verification.columns.tolist())
# Automated Task 4 vs Task 5 comparison

previous_comparison = verification.copy()

previous_comparison["experiment"] = (
    previous_comparison["config_id"].map(config_mapping)
)

assert previous_comparison["experiment"].notna().all()

# Give Task 4 and Task 5 metrics explicit names before merging.
# Task 4 verification stores its independently reproduced values
# in new_mean_macro_f1 and new_std_macro_f1.
required_task4_columns = {
    "target", "config_id", "new_mean_macro_f1", "new_std_macro_f1"
}
missing_task4_columns = required_task4_columns.difference(
    previous_comparison.columns
)
assert not missing_task4_columns, (
    f"Task 4 verification is missing columns: {sorted(missing_task4_columns)}"
)

previous_comparison = previous_comparison.rename(
    columns={
        "new_mean_macro_f1": "task4_mean_macro_f1",
        "new_std_macro_f1": "task4_std_macro_f1"
    }
)

task5_metrics = summary_df[[
    "target",
    "experiment",
    "mean_macro_f1",
    "std_macro_f1"
]].rename(
    columns={
        "mean_macro_f1": "task5_mean_macro_f1",
        "std_macro_f1": "task5_std_macro_f1"
    }
)

comparison_df = previous_comparison.merge(
    task5_metrics,
    on=["target", "experiment"],
    validate="one_to_one"
)

assert len(comparison_df) == 8

comparison_df["task5_task4_mean_difference"] = (
    comparison_df["task5_mean_macro_f1"] -
    comparison_df["task4_mean_macro_f1"]
)

comparison_df["task5_task4_std_difference"] = (
    comparison_df["task5_std_macro_f1"] -
    comparison_df["task4_std_macro_f1"]
)

comparison_df["mean_match"] = np.isclose(
    comparison_df["task4_mean_macro_f1"],
    comparison_df["task5_mean_macro_f1"],
    atol=1e-6,
    rtol=0
)

comparison_df["std_match"] = np.isclose(
    comparison_df["task4_std_macro_f1"],
    comparison_df["task5_std_macro_f1"],
    atol=1e-6,
    rtol=0
)

comparison_df["task5_task4_status"] = np.where(
    comparison_df["mean_match"] &
    comparison_df["std_match"],
    "MATCH",
    "DIFFERENCE"
)

comparison_df.to_csv(
    OUTPUT_DIR / "previous_stages_comparison.csv",
    index=False
)

print("\nTASK 5 VS TASK 4 COMPARISON")

print(comparison_df[[
    "target",
    "experiment",
    "task5_task4_mean_difference",
    "task5_task4_std_difference",
    "task5_task4_status"
]].to_string(index=False))

print("\nComparison status counts:")

print(
    comparison_df["task5_task4_status"].value_counts()
)

final_check(
    "Task 4 vs Task 5: all 8 mean/std comparisons match",
    comparison_df["task5_task4_status"].eq("MATCH").all()
)

print("\nPrevious stages comparison saved successfully.")
# Save final validation results, including the Task 4 vs Task 5 comparison check.
final_validation_df = pd.DataFrame(final_checks)

print("\nUPDATED FINAL VALIDATION SUMMARY")
print("Total checks:", len(final_validation_df))
print("Passed:", (final_validation_df["status"] == "PASS").sum())
print("Failed:", (final_validation_df["status"] == "FAIL").sum())

final_validation_df.to_csv(
    OUTPUT_DIR / "final_validation_results.csv",
    index=False
)

print("\nFinal validation results saved successfully.")




