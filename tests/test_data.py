"""Dataset loading and data validation."""
import pandas as pd

QUEUES = {"Billing and Payments", "Customer Service", "General Inquiry", "Human Resources", "IT Support",
          "Product Support", "Returns and Exchanges", "Sales and Pre-Sales", "Service Outages and Maintenance",
          "Technical Support"}


def test_raw_dataset_loads(root):
    raw = pd.read_csv(root / "Data/rowdata.csv")
    assert raw.shape == (28587, 16)
    assert {"subject", "body", "queue", "priority", "language"} <= set(raw.columns)


def test_final_dimensions(train, test):
    assert train.shape == (15497, 31) and test.shape == (3873, 31)


def test_required_columns_and_types(train, test):
    for df in (train, test):
        for c in ("source_row_id", "group_id", "processed_text", "queue", "priority", "cleaned_text"):
            assert c in df.columns
        assert pd.api.types.is_integer_dtype(df["source_row_id"])
        assert pd.api.types.is_integer_dtype(df["group_id"])
        assert pd.api.types.is_string_dtype(df["processed_text"])


def test_no_missing_in_key_columns(train, test):
    key = ["source_row_id", "group_id", "processed_text", "queue", "priority"]
    assert not train[key].isna().any().any() and not test[key].isna().any().any()


def test_ids_unique(train, test):
    assert train.source_row_id.is_unique and test.source_row_id.is_unique


def test_label_sets(train, test):
    for df in (train, test):
        assert set(df.queue) == QUEUES
        assert set(df.priority) == {"low", "medium", "high"}


def test_train_test_separation(train, test):
    assert not set(train.source_row_id) & set(test.source_row_id)
    assert not set(train.group_id) & set(test.group_id)
    assert not set(train.processed_text) & set(test.processed_text)


def test_manual_exclusion_of_ticket_9697(train, test):
    assert 9697 not in set(test.source_row_id) and 9697 not in set(train.source_row_id)


def test_processed_text_not_empty(train, test):
    assert (train.processed_text.str.strip() != "").all() and (test.processed_text.str.strip() != "").all()


def test_shared_cv_row_ids_match_training_set(root, train):
    ids = pd.read_csv(root / "Models/Shared/train_row_ids.csv")
    assert ids[["source_row_id", "group_id"]].equals(train[["source_row_id", "group_id"]])
