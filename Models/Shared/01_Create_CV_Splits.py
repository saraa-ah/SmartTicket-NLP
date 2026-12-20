
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Project paths
ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    ROOT / "Data" / "Processed" /
    "train_Hadeel_english_corrected.csv.gz"
)

OUTPUT_DIR = ROOT / "Models" / "Shared"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
TARGETS = ["queue", "priority"]
N_SPLITS = 3
RANDOM_STATE = 42

# Load training data only
train = pd.read_csv(TRAIN_PATH)
required_columns = [
    "source_row_id",
    "group_id",
    "queue",
    "priority"
]

assert set(required_columns).issubset(train.columns)
assert train["source_row_id"].is_unique
assert train[required_columns].notna().all().all()

print("Training rows:", len(train))
print("Training data validation: PASS")

# Save row-order reference
train[["source_row_id", "group_id"]].to_csv(
    OUTPUT_DIR / "train_row_ids.csv",
    index=False
)

summary = []

# Generate separate folds for each target
for target in TARGETS:

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    y = train[target].to_numpy()
    groups = train["group_id"].to_numpy()

    folds = list(
        splitter.split(
            np.zeros(len(train)),
            y,
            groups
        )
    )

    saved_arrays = {}
    validation_indices = []

    for fold_number, (tr, va) in enumerate(
        folds, start=1
    ):

        assert set(groups[tr]).isdisjoint(groups[va])
        assert set(tr).isdisjoint(va)
        assert len(tr) + len(va) == len(train)

        saved_arrays[f"fold_{fold_number}_train"] = tr
        saved_arrays[f"fold_{fold_number}_validation"] = va

        validation_indices.extend(va.tolist())

        summary.append({
            "target": target,
            "fold": fold_number,
            "training_rows": len(tr),
            "validation_rows": len(va),
            "group_overlap": "PASS"
        })

        print(
            f"{target} | Fold {fold_number}: "
            f"Train={len(tr)}, Validation={len(va)}"
        )

    assert sorted(validation_indices) == list(
        range(len(train))
    )

    np.savez_compressed(
        OUTPUT_DIR / f"{target}_cv_splits.npz",
        **saved_arrays
    )

    print(f"{target} split validation: PASS")

# Save summary
pd.DataFrame(summary).to_csv(
    OUTPUT_DIR / "cv_split_summary.csv",
    index=False
)

print("\nAll CV splits generated successfully.")
