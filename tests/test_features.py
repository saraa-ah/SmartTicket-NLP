"""Feature extraction and integration."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from conftest import NUM


def test_numeric_feature_files_aligned(root, train, test):
    for split, df in (("train", train), ("test", test)):
        extra = pd.read_csv(root / f"Features/Remas/extra_features_{split}.csv")
        assert list(extra[NUM].columns) == NUM
        assert extra[["source_row_id", "group_id"]].equals(df[["source_row_id", "group_id"]])
        assert np.isfinite(extra[NUM]).all().all() and (extra[NUM] >= 0).all().all()
        assert extra.has_subject.isin([0, 1]).all()


def test_numeric_features_definition(root, train):
    extra = pd.read_csv(root / "Features/Remas/extra_features_train.csv")
    assert (extra.word_count == train.processed_text.str.split().str.len()).all()
    assert (extra.char_count == train.processed_text.str.len()).all()


def test_tfidf_configuration_and_training_only_fit(root, train):
    vec = joblib.load(root / "Features/Hadeel/bigram_vectorizer.joblib")
    p = vec.get_params()
    assert p["ngram_range"] == (1, 2) and p["lowercase"] is False and p["token_pattern"] == r"\S+"
    assert p["min_df"] == 2 and p["max_df"] == 0.95 and p["sublinear_tf"] is True and p["norm"] == "l2"
    # fitted on training text only: its document-frequency statistics reproduce from train
    assert vec.idf_.shape[0] == len(vec.vocabulary_)
    fresh = vec.__class__(**p).fit(train.processed_text)
    assert fresh.vocabulary_ == vec.vocabulary_


def test_feature_dimensions(root, train, test):
    cfg = json.loads((root / "Features/Safa/selected_feature_config.json").read_text(encoding="utf-8"))
    for target in ("queue", "priority"):
        width = cfg[target]["final_train_shape"][1]
        for split, df in (("train", train), ("test", test)):
            m = sparse.load_npz(root / f"Features/Safa/{target}_{split}_features.npz")
            assert m.shape == (len(df), width)
    assert cfg["queue"]["final_train_shape"][1] == 47712 and cfg["priority"]["final_train_shape"][1] == 47717


def test_scaler_is_fitted_on_training_data_only(root, train):
    bundle = joblib.load(root / "Models/Model_One/artifacts/best_priority_logistic_regression.joblib")
    extra = pd.read_csv(root / "Features/Remas/extra_features_train.csv")[NUM].to_numpy(float)
    assert bundle["scaler"].n_samples_seen_ == len(train)
    np.testing.assert_allclose(bundle["scaler"].mean_, extra.mean(axis=0), rtol=1e-7)


def test_column_selector_transformer(root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ft", root / "Feature Engineering/feature_transformers.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    df = pd.DataFrame({"processed_text": ["a b", None], "word_count": [2, 0]})
    assert list(mod.DataFrameColumnSelector(["processed_text"], one_dimensional=True).transform(df)) == ["a b", ""]
    assert mod.DataFrameColumnSelector(["word_count"]).transform(df).shape == (2, 1)
