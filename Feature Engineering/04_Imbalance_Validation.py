import pandas as pd
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Training dataset only
TRAIN_PATH = (
    PROJECT_ROOT
    / "Rerun_Results"
    / "Data"
    / "Processed"
    / "train_Hadeel_english_corrected.csv.gz"
)

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "Rerun_Results" / "Reports" / "ClassImbalance"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("TASK 4: CLASS IMBALANCE HANDLING")
print("=" * 60)

# Load training data
print("\n1. Loading training dataset...")

train_df = pd.read_csv(TRAIN_PATH)

print("Dataset loaded successfully!")
print("Total rows:", len(train_df))

# Check required labels
targets = ["queue", "priority"]

for target in targets:
    if target not in train_df.columns:
        raise ValueError(f"Missing column: {target}")

# Analyze class distribution
all_results = []

for target in targets:

    print("\n" + "=" * 60)
    print(f"2. ANALYZING {target.upper()}")
    print("=" * 60)

    counts = train_df[target].value_counts(dropna=False)

    percentages = (
        train_df[target]
        .value_counts(normalize=True, dropna=False) * 100
    )

    results = pd.DataFrame({
        "Class": counts.index.astype(str),
        "Count": counts.values,
        "Percentage": percentages.values.round(2)
    })

    results["Target"] = target

    print(results.to_string(index=False))

    valid_counts = train_df[target].value_counts()

    if len(valid_counts) > 0:

        ratio = valid_counts.max() / valid_counts.min()

        print("\nLargest class:", valid_counts.idxmax())
        print("Smallest class:", valid_counts.idxmin())
        print("Imbalance ratio:", round(ratio, 2))

    all_results.append(results)

# Save baseline distribution
final_results = pd.concat(
    all_results,
    ignore_index=True
)

output_file = OUTPUT_DIR / "class_distribution_before.csv"

final_results.to_csv(output_file, index=False)

print("\n" + "=" * 60)
print("BASELINE ANALYSIS COMPLETED!")
print("Results saved to:", output_file)
print("=" * 60)