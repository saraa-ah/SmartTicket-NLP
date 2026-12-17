# SmartTicket-NLP
# Random Forest Classification
# Queue and Priority Prediction

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
# 2. Configuration

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "Data/Processed/train_Hadeel_english_corrected.csv.gz"

EXTRA_PATH = ROOT / "Features/Remas/extra_features_train.csv"

SHARED_DIR = ROOT / "Models/Shared"

OUTPUT_DIR = ROOT / "Models/Random_Forest"

TEXT_COL = "processed_text"

TARGETS = ["queue", "priority"]

NUMERIC_FEATURES = [
    "word_count",
    "char_count",
    "subject_length",
    "body_length",
    "has_subject"
]

EXPECTED_TRAIN_ROWS = 15497
RANDOM_STATE = 42
N_SPLITS = 3

TFIDF_PARAMS = dict(
    ngram_range=(1, 2),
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
    dtype=np.float32
)
# 3. Load and Validate Data

train = pd.read_csv(TRAIN_PATH)
train_extra = pd.read_csv(EXTRA_PATH)

shared_ids = pd.read_csv(
    SHARED_DIR / "train_row_ids.csv"
)

assert len(train) == EXPECTED_TRAIN_ROWS
assert len(train_extra) == len(train)
assert len(shared_ids) == len(train)

required_columns = [
    "source_row_id",
    "group_id",
    TEXT_COL,
    "queue",
    "priority"
]

assert set(required_columns).issubset(train.columns)
assert train[required_columns].notna().all().all()
assert train["source_row_id"].is_unique
assert train[TEXT_COL].str.strip().ne("").all()

for col in ["source_row_id", "group_id"]:
    assert train[col].astype(str).equals(
        train_extra[col].astype(str)
    )

    assert train[col].astype(str).equals(
        shared_ids[col].astype(str)
    )

assert set(NUMERIC_FEATURES).issubset(
    train_extra.columns
)

assert np.isfinite(
    train_extra[NUMERIC_FEATURES].to_numpy(dtype=float)
).all()

X = pd.concat(
    [
        train[[TEXT_COL]].reset_index(drop=True),
        train_extra[NUMERIC_FEATURES].reset_index(drop=True)
    ],
    axis=1
)

groups = train["group_id"].to_numpy()

print("Training rows:", len(train))
print("Input columns:", X.shape[1])
print("Data validation: PASS")
print("Row alignment: PASS")

# 4. Feature Pipeline

def build_feature_pipeline(target):

    transformers = [
        (
            "text",
            TfidfVectorizer(**TFIDF_PARAMS),
            TEXT_COL
        )
    ]

    if target == "priority":
        transformers.append(
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0
    )
# 5. Model Training

PARAM_GRID = [
    {
        "n_estimators": 60,
        "max_depth": None,
        "min_samples_leaf": 1
    },
    {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1
    },
    {
        "n_estimators": 100,
        "max_depth": 40,
        "min_samples_leaf": 2
    }
]


def build_model(params):

    return RandomForestClassifier(
        **params,
        class_weight="balanced",
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=2
    )


def load_cv_splits(target):

    split_path = SHARED_DIR / f"{target}_cv_splits.npz"

    folds = []

    with np.load(split_path) as saved_splits:

        for fold in range(1, N_SPLITS + 1):

            tr = saved_splits[f"fold_{fold}_train"]
            va = saved_splits[f"fold_{fold}_validation"]

            assert len(np.unique(tr)) == len(tr)
            assert len(np.unique(va)) == len(va)

            assert set(tr).isdisjoint(va)

            assert set(tr) | set(va) == set(range(len(X)))

            assert set(groups[tr]).isdisjoint(groups[va])

            folds.append((tr, va))

    all_validation = np.concatenate(
        [va for tr, va in folds]
    )

    assert np.array_equal(
        np.sort(all_validation),
        np.arange(len(X))
    )

    return folds

# 6. Cross-Validation and Model Evaluation

fold_results = []

for target in TARGETS:

    y = train[target].to_numpy()
    folds = load_cv_splits(target)

    print(f"\nTraining target: {target}", flush=True)

    for fold, (tr, va) in enumerate(folds, start=1):

        feature_start = time.perf_counter()

        feature_pipeline = build_feature_pipeline(target)

        X_tr = feature_pipeline.fit_transform(
            X.iloc[tr], y[tr]
        )

        feature_time = time.perf_counter() - feature_start

        X_va = feature_pipeline.transform(X.iloc[va])

        assert X_tr.shape[1] == X_va.shape[1]
        assert np.isfinite(X_tr.data).all()
        assert np.isfinite(X_va.data).all()

        for config_id, params in enumerate(
            PARAM_GRID, start=1
        ):

            print(
                f"{target} | Fold {fold} | Config {config_id}",
                flush=True
            )

            model = build_model(params)

            start = time.perf_counter()

            model.fit(X_tr, y[tr])

            model_time = time.perf_counter() - start

            predictions = model.predict(X_va)

            result = {
                "target": target,
                "config_id": config_id,
                "fold": fold,
                "accuracy": accuracy_score(
                    y[va], predictions
                ),
                "macro_precision": precision_score(
                    y[va], predictions,
                    average="macro",
                    zero_division=0
                ),
                "macro_recall": recall_score(
                    y[va], predictions,
                    average="macro",
                    zero_division=0
                ),
                "macro_f1": f1_score(
                    y[va], predictions,
                    average="macro",
                    zero_division=0
                ),
                "training_time_seconds": (
                    feature_time + model_time
                ),
                "n_features": X_tr.shape[1]
            }

            fold_results.append(result)

            print(
                f"Macro F1: {result['macro_f1']:.4f}",
                flush=True
            )

            del model

fold_df = pd.DataFrame(fold_results)

assert len(fold_df) == 18

fold_df.to_csv(
    OUTPUT_DIR / "cv_fold_results.csv",
    index=False
)

print("\nCross-validation completed.")

# 7. Summarize Results and Save Best Models

summary = fold_df.groupby(
    ["target", "config_id"]
).agg(
    mean_accuracy=("accuracy", "mean"),
    mean_macro_precision=("macro_precision", "mean"),
    mean_macro_recall=("macro_recall", "mean"),
    mean_macro_f1=("macro_f1", "mean"),
    std_macro_f1=("macro_f1", lambda x: x.std(ddof=0)),
    mean_training_time=("training_time_seconds", "mean")
).reset_index()

summary.to_csv(
    OUTPUT_DIR / "cv_summary.csv",
    index=False
)

best_hyperparameters = {}

for target in TARGETS:

    target_results = summary[
        summary["target"] == target
    ]

    best_row = target_results.sort_values(
        ["mean_macro_f1", "std_macro_f1", "config_id"],
        ascending=[False, True, True]
    ).iloc[0]

    best_config_id = int(best_row["config_id"])

    best_params = PARAM_GRID[best_config_id - 1]

    best_hyperparameters[target] = {
        "config_id": best_config_id,
        "parameters": best_params,
        "class_weight": "balanced",
        "max_features": "sqrt",
        "random_state": RANDOM_STATE,
        "n_jobs": 2,
        "mean_macro_f1": float(best_row["mean_macro_f1"]),
        "std_macro_f1": float(best_row["std_macro_f1"])
    }

    print(f"\nBest configuration for {target}:")
    print(best_params)

    final_pipeline = Pipeline([
        ("features", build_feature_pipeline(target)),
        ("classifier", build_model(best_params))
    ])

    y = train[target].to_numpy()

    print(f"Training final {target} model...", flush=True)

    final_pipeline.fit(X, y)

    model_path = OUTPUT_DIR / f"best_{target}_model.joblib"

    joblib.dump(final_pipeline, model_path, compress=3)

    loaded_model = joblib.load(model_path)

    assert np.array_equal(
        final_pipeline.predict(X.iloc[:10]),
        loaded_model.predict(X.iloc[:10])
    )

    print(f"Saved model: {model_path.name}")
    print("Model reload verification: PASS")

    del final_pipeline
    del loaded_model

with open(
    OUTPUT_DIR / "best_hyperparameters.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        best_hyperparameters,
        file,
        indent=4
    )

print("\nCross-validation summary:")
print(summary.to_string(index=False))

print("\nRandom Forest training completed successfully.")

