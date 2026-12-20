"""
SmartTicket-NLP
TASK 3: Additional Feature Engineering

Input:
1. Data/Processed/train_Hadeel_english_corrected.csv.gz
2. Data/Processed/test_Hadeel_model_ready.csv

Expected rows:
- Training: 15,497
- Final Testing: 3,873

Outputs:
1. Features/Remas/extra_features_train.csv
2. Features/Remas/extra_features_test.csv
3. Reports/FeatureEngineering/03_Additional_Features_Remas_Report.md

Generated features:
- word_count
- char_count
- subject_length
- body_length
- has_subject

Important:
- Original input datasets are not modified.
- Labels are not used as input features.
- source_row_id and group_id are preserved when available.
- No model training or feature selection is performed here.
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
TRAIN_FILE = (PROJECT_DIR/ "Rerun_Results"/ "Data"/ "Processed"/"train_Hadeel_english_corrected.csv.gz")

TEST_FILE = (PROJECT_DIR/ "Rerun_Results"/ "Data"/ "Processed" /"test_Hadeel_model_ready.csv")
FEATURES_DIR = PROJECT_DIR / "Rerun_Results" / "Features" / "Remas"

TRAIN_OUTPUT = FEATURES_DIR / "extra_features_train.csv"
TEST_OUTPUT = FEATURES_DIR / "extra_features_test.csv"
REPORT_DIR = PROJECT_DIR / "Rerun_Results" / "Reports" / "Feature_Engineering"

REPORT_FILE = (REPORT_DIR/ "03_Additional_Features_Remas_Report.md")

EXPECTED_TRAIN_ROWS = 15497
EXPECTED_TEST_ROWS = 3873

REQUIRED_COLUMNS = ["subject", "body"]
ID_CANDIDATES = ["source_row_id", "ticket_id", "ticketid", "id"]
GROUP_COLUMN = "group_id"

FEATURE_COLUMNS = [
    "word_count",
    "char_count",
    "subject_length",
    "body_length",
    "has_subject"
]

def load_dataset(file_path, dataset_name):
    if not file_path.exists():
        raise FileNotFoundError(f"{dataset_name} file not found: {file_path}")

    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()
    missing_columns = [column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: "
            f"{missing_columns}")

    print(f"{dataset_name} loaded successfully.")
    print(f"Rows: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    return df

def determine_text_source(train_df, test_df):
    train_has_processed = "processed_text" in train_df.columns
    test_has_processed = "processed_text" in test_df.columns
    if train_has_processed != test_has_processed:
        raise ValueError(
            "processed_text must either exist in both datasets "
            "or be absent from both datasets."
        )

    if train_has_processed and test_has_processed:
        print(
            "Text source: processed_text "
            "(available in both datasets)."
        )
        return "processed_text"

    print(
        "processed_text is not available in both datasets. "
        "Using subject + body as the text source."
    )

    return "subject_body"

def clean_text(series):
    return (series.fillna("").astype(str))

def get_text_source(df, text_source):
    if text_source == "processed_text":
        return clean_text(df["processed_text"])

    subject = clean_text(df["subject"]).str.strip()
    body = clean_text(df["body"]).str.strip()
    return (subject + " " + body).str.strip()

def extract_features(df, text_source):

    features_df = pd.DataFrame(index=df.index)
    id_columns = [column
        for column in df.columns
        if column.lower() in ID_CANDIDATES
    ]
    for column in id_columns:
        features_df[column] = df[column]

    if GROUP_COLUMN in df.columns:
        features_df[GROUP_COLUMN] = df[GROUP_COLUMN]

    if not id_columns:
        features_df["source_row_index"] = range(len(df))

    text = get_text_source(df, text_source)
    subject = clean_text(df["subject"]).str.strip()
    body = clean_text(df["body"]).str.strip()

    features_df["word_count"] = text.apply(
        lambda value: len(value.split())
    )

    features_df["char_count"] = text.apply(len)
    features_df["subject_length"] = subject.apply(len)
    features_df["body_length"] = body.apply(len)
    features_df["has_subject"] = subject.apply(
        lambda value: 1 if value else 0)
    return features_df

def validate_features(
    original_df,
    features_df,
    dataset_name,
    expected_rows):

    if len(original_df) != len(features_df):
        raise ValueError(f"{dataset_name}: Row count changed.")

    if len(original_df) != expected_rows:
        raise ValueError(f"{dataset_name}: Expected {expected_rows} rows, "
            f"but found {len(original_df)}.")

    missing_columns = [column
        for column in FEATURE_COLUMNS
        if column not in features_df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{dataset_name}: Missing generated features: "
            f"{missing_columns}"
        )
    missing_values = (features_df[FEATURE_COLUMNS].isna().sum())

    if missing_values.sum() > 0:
        raise ValueError(
            f"{dataset_name}: Missing values found in features."
        )

    if (features_df[FEATURE_COLUMNS] < 0).any().any():
        raise ValueError(
            f"{dataset_name}: Negative feature values found."
        )

    if not features_df["has_subject"].isin([0, 1]).all():
        raise ValueError(
            f"{dataset_name}: Invalid has_subject values."
        )

    if not features_df.index.equals(original_df.index):
        raise ValueError(
            f"{dataset_name}: Original row order was not preserved."
        )

    for column in original_df.columns:
        if column.lower() in ID_CANDIDATES:
            if column not in features_df.columns or not original_df[column].equals(features_df[column]):
                raise ValueError(f"{dataset_name}: {column} was not preserved.")

    if GROUP_COLUMN in original_df.columns:
        if GROUP_COLUMN not in features_df.columns:
            raise ValueError(
                f"{dataset_name}: group_id was not preserved."
            )
        if not (original_df[GROUP_COLUMN].reset_index(drop=True)
            .equals(features_df[GROUP_COLUMN].reset_index(drop=True))):
            raise ValueError(
                f"{dataset_name}: group_id values changed."
            )
    print(f"{dataset_name}: All validation checks passed.")

def dataframe_to_markdown(df):
    headers = [str(column) for column in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]
    for _, row in df.iterrows():
        values = [
            str(value).replace("|", "\\|")
            for value in row
        ]

        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)

def create_report(
    train_df,
    test_df,
    train_features,
    test_features,
    text_source
):
    train_stats = (
        train_features[FEATURE_COLUMNS]
        .describe()
        .round(2)
        .reset_index()
    )
    test_stats = (
        test_features[FEATURE_COLUMNS]
        .describe()
        .round(2)
        .reset_index()
    )
    train_missing = (
        train_features[FEATURE_COLUMNS]
        .isna()
        .sum()
        .reset_index()
    )
    train_missing.columns = [
        "Feature",
        "Missing Values"
    ]
    test_missing = (
        test_features[FEATURE_COLUMNS]
        .isna()
        .sum()
        .reset_index()
    )
    test_missing.columns = [
        "Feature",
        "Missing Values"
    ]
    preserved_columns = [
        column
        for column in train_features.columns
        if column not in FEATURE_COLUMNS
    ]
    all_features = pd.concat(
        [train_features[FEATURE_COLUMNS], test_features[FEATURE_COLUMNS]],
        ignore_index=True
    )
    no_negative_values = not (all_features < 0).any().any()
    binary_subject = all_features["has_subject"].isin([0, 1]).all()
    row_order_preserved = (
        train_features.index.equals(train_df.index)
        and test_features.index.equals(test_df.index)
    )
    id_columns = [column for column in train_df.columns
                  if column.lower() in ID_CANDIDATES]
    ids_preserved = bool(id_columns) and all(
        column in test_df.columns
        and column in train_features.columns
        and column in test_features.columns
        and train_df[column].equals(train_features[column])
        and test_df[column].equals(test_features[column])
        for column in id_columns
    )
    validation_results = [
        [
            "Training row count",
            len(train_df),
            "PASS" if len(train_df) == len(train_features) else "FAIL"
        ],
        [
            "Testing row count",
            len(test_df),
            "PASS" if len(test_df) == len(test_features) else "FAIL"
        ],
        [
            "Training expected row count",
            EXPECTED_TRAIN_ROWS,
            "PASS" if len(train_df) == EXPECTED_TRAIN_ROWS else "FAIL"
        ],
        [
            "Testing expected row count",
            EXPECTED_TEST_ROWS,
            "PASS" if len(test_df) == EXPECTED_TEST_ROWS else "FAIL"
        ],
        [
            "Training missing feature values",
            int(train_missing["Missing Values"].sum()),
            "PASS" if train_missing["Missing Values"].sum() == 0 else "FAIL"
        ],
        [
            "Testing missing feature values",
            int(test_missing["Missing Values"].sum()),
            "PASS" if test_missing["Missing Values"].sum() == 0 else "FAIL"
        ],
        [
            "Negative feature values",
            int((all_features < 0).sum().sum()),
            "PASS" if no_negative_values else "FAIL"
        ],
        [
            "has_subject contains only 0 and 1",
            "Checked",
            "PASS" if binary_subject else "FAIL"
        ],
        [
            "Original row order preserved",
            "Checked",
            "PASS" if row_order_preserved else "FAIL"
        ],
        [
            "Original ticket IDs preserved",
            ", ".join(id_columns) if id_columns else "No ID column found",
            "PASS" if ids_preserved else "FAIL"
        ]
    ]
    validation_df = pd.DataFrame(
        validation_results,
        columns=["Validation", "Result Details", "Status"]
    )

    report = f"""# TASK 3: Additional Feature Engineering Report

## 1. Introduction

This task extracts additional numerical features from support ticket
text data.

The generated features will later be integrated with TF-IDF features
for Queue Classification and Priority Classification.

No model training or feature selection is performed in this task.

## 2. Input Datasets

| Dataset | Rows |
|---|---:|
| Training | {len(train_df)} |
| Final Testing | {len(test_df)} |

Training file:
`{TRAIN_FILE.name}`

Testing file:
`{TEST_FILE.name}`

## 3. Text Source

The text source used for word_count and char_count is:

`{text_source}`

If processed_text is available in both datasets, it is used.

Otherwise, subject and body are combined to create the text source.

The same text source is used for training and testing.

## 4. Extracted Features

| Feature | Description |
|---|---|
| word_count | Number of words in the selected text source |
| char_count | Number of characters in the selected text source |
| subject_length | Number of characters in subject after trimming whitespace |
| body_length | Number of characters in body after trimming whitespace |
| has_subject | 1 if subject contains text, otherwise 0 |

## 5. Feature Extraction Method

- Missing text values are treated as empty strings.
- word_count is calculated using split().
- char_count is calculated using the length of the selected text.
- subject_length counts the trimmed subject characters.
- body_length counts the trimmed body characters.
- has_subject indicates whether a subject is present.

The original datasets are not modified.

## 6. Training Feature Statistics

{dataframe_to_markdown(train_stats)}

## 7. Testing Feature Statistics

{dataframe_to_markdown(test_stats)}

## 8. Missing Values Check

### Training

{dataframe_to_markdown(train_missing)}

### Testing

{dataframe_to_markdown(test_missing)}

## 9. Validation Results

{dataframe_to_markdown(validation_df)}

## 10. Preserved Identification Columns

The following non-feature columns were preserved when available:

{", ".join(preserved_columns) if preserved_columns else "source_row_index"}

These columns are retained for matching generated features with their
original tickets and supporting later Group-aware validation.

They must not be treated as numerical model input features.

## 11. Data Leakage Considerations

- Queue and priority labels are not used to generate these features.
- No information from target labels is included in the generated features.
- No TF-IDF fitting or feature selection is performed in this task.
- No resampling is performed.
- The original training and final testing files remain unchanged.

## 12. Output Files

- `Features/Remas/extra_features_train.csv`
- `Features/Remas/extra_features_test.csv`

- `Reports/FeatureEngineering/03_Additional_Features_Remas_Report.md`

## 13. Limitations

- These features describe text length and subject availability.
- They do not capture the semantic meaning of ticket content.
- Their usefulness must be evaluated during Group-aware Cross Validation.
- Further comparison is required before deciding whether to integrate
  them with TF-IDF features.

## 14. Conclusion

Five additional numerical features were extracted from the training
and final testing datasets.

The generated files preserve the original row order and available
ticket/group identifiers, and are prepared for later feature integration.

**Status:** Feature extraction and validation completed successfully.
"""
    REPORT_FILE.write_text(
        report,
        encoding="utf-8"
    )
def main():
    print("=" * 60)
    print("SmartTicket-NLP")
    print("TASK 3: Additional Feature Engineering")
    print("=" * 60)
    print("\n1. Loading datasets...")

    train_df = load_dataset(TRAIN_FILE,"Training Dataset")
    test_df = load_dataset(TEST_FILE,"Final Testing Dataset")

    print("\n2. Checking dataset sizes...")
    print("Training rows:", len(train_df))
    print("Final testing rows:", len(test_df))
    print("\n3. Determining text source...")
    text_source = determine_text_source(train_df,test_df)
    print("\n4. Extracting training features...")
    train_features = extract_features(train_df,text_source)
    print("\n5. Extracting testing features...")
    test_features = extract_features(test_df,text_source)
    print("\n6. Validating training features...")
    validate_features(train_df,train_features,"Training Dataset",
                      EXPECTED_TRAIN_ROWS
                      )
    print("\n7. Validating testing features...")
    validate_features(test_df,test_features,"Final Testing Dataset",
        EXPECTED_TEST_ROWS
    )
    print("\n8. Creating output directories...")
    FEATURES_DIR.mkdir(parents=True,exist_ok=True)
    REPORT_DIR.mkdir(parents=True,exist_ok=True)
    print("\n9. Saving feature files...")
    train_features.to_csv(
        TRAIN_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )
    test_features.to_csv(
        TEST_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )
    print("\n10. Creating report...")
    create_report(
        train_df,
        test_df,
        train_features,
        test_features,
        text_source
    )
    print("\n" + "=" * 60)
    print("Feature Engineering completed successfully!")
    print("=" * 60)
    print("\nTraining features:", TRAIN_OUTPUT)
    print("Testing features:", TEST_OUTPUT)
    print("Report:", REPORT_FILE)

if __name__ == "__main__":
    main()