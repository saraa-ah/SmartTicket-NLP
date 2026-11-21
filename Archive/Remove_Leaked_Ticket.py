import pandas as pd
from pathlib import Path

data = Path("Data/Processed")

test = pd.read_csv(
    data / "test_Hadeel_english_corrected.csv",
    keep_default_na=False
)

test = test[
    test["source_row_id"].astype(str) != "9697"
]

test.to_csv(
    data / "test_Hadeel_model_ready.csv",
    index=False
)

print("Final test rows:", len(test))