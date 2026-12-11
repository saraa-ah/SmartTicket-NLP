
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

train_path = ROOT / "Data" / "Processed" / "train_Hadeel_english_corrected.csv.gz"
test_path = ROOT / "Data" / "Processed" / "test_Hadeel_model_ready.csv"

columns = [
    "source_row_id",
    "subject",
    "body",
    "cleaned_subject",
    "cleaned_body",
    "cleaned_text",
    "processed_text",
    "queue",
    "priority",
    "group_id",
    "label_conflict_group",
]

train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
test = pd.read_csv(test_path, dtype=str, keep_default_na=False)

pairs = [
    ("train", train, ["1498", "27276"]),
    ("test", test, ["6143", "22756"]),
]

results = []

for split_name, df, ids in pairs:
    df["source_row_id"] = df["source_row_id"].astype(str)
    selected = df[df["source_row_id"].isin(ids)].copy()

    if len(selected) != len(ids):
        found = selected["source_row_id"].tolist()
        raise ValueError(
            f"{split_name}: Expected IDs {ids}, found {found}"
        )

    selected.insert(0, "split", split_name)
    available = ["split"] + [c for c in columns if c in selected.columns]
    results.append(selected[available])

output = pd.concat(results, ignore_index=True)

output_path = ROOT / "duplicate_pairs_review.csv"
output.to_csv(output_path, index=False, encoding="utf-8-sig")

print("Extraction successful.")
print(f"Rows: {len(output)}")
print(f"Output: {output_path}")
print(output[["split", "source_row_id"]].to_string(index=False))
