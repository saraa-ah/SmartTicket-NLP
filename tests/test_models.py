"""Label mapping, model loading, compatibility and reproduction of the reported test metrics."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from conftest import NUM

ARTIFACTS = {
    ("Logistic Regression", "queue"): "Models/Model_One/artifacts/best_queue_logistic_regression.joblib",
    ("Logistic Regression", "priority"): "Models/Model_One/artifacts/best_priority_logistic_regression.joblib",
    ("Linear SVM", "queue"): "Models/Model_Two/best_queue_linear_svc.joblib",
    ("Linear SVM", "priority"): "Models/Model_Two/best_priority_linear_svc.joblib",
    ("Multinomial Naive Bayes", "queue"): "Models/Model_Three/models/best_queue_multinomial_nb.joblib",
    ("Multinomial Naive Bayes", "priority"): "Models/Model_Three/models/best_priority_multinomial_nb.joblib",
    ("Random Forest", "queue"): "Models/Random_Forest/best_queue_model.joblib",
    ("Random Forest", "priority"): "Models/Random_Forest/best_priority_model.joblib",
}


@pytest.mark.parametrize("key", list(ARTIFACTS))
def test_model_loads_without_version_warning(root, train, key):
    from sklearn.exceptions import InconsistentVersionWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj = joblib.load(root / ARTIFACTS[key])
    assert not [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
    model = obj["model"] if isinstance(obj, dict) else obj.named_steps["classifier"]
    assert set(model.classes_) == set(train[key[1]])
    assert model.n_features_in_ == (47712 if key[1] == "queue" else 47717)


def test_selected_models_frozen(root):
    sel = json.loads((root / "Models/Model_Comparison/cv_selection.json").read_text(encoding="utf-8"))["winners"]
    assert sel == {"queue": "Linear SVM", "priority": "Logistic Regression"}


def test_reported_test_f1_is_reproduced(root, predictor, test):
    """Recompute macro-F1 of both selected models on the full held-out set and compare with Evaluation/test_comparison.csv."""
    from inference import TicketPredictor  # noqa: F401
    comp = pd.read_csv(root / "Evaluation/test_comparison.csv")
    extra = pd.read_csv(root / "Features/Remas/extra_features_test.csv")
    for tm in (predictor.queue, predictor.priority):
        text = tm.vectorizer.transform(test.processed_text)
        if tm.numeric_columns:
            from scipy import sparse
            X = sparse.hstack([text, sparse.csr_matrix(tm.scaler.transform(extra[NUM].to_numpy(float)))], format="csr")
        else:
            X = text
        pred = tm.model.predict(X)
        f1 = f1_score(test[tm.target], pred, average="macro", zero_division=0)
        ref = float(comp[(comp.target == tm.target) & (comp.model == tm.model_name)].macro_f1.iloc[0])
        assert abs(f1 - ref) < 1e-9, (tm.target, f1, ref)


def test_cv_splits_have_no_group_overlap(root, train):
    for target in ("queue", "priority"):
        data = np.load(root / f"Models/Shared/{target}_cv_splits.npz", allow_pickle=True)
        keys = list(data.keys())
        assert keys
        # every train/validation pair must be group-disjoint
        trs = sorted(k for k in keys if k.endswith("_train"))
        vas = sorted(k for k in keys if k.endswith("_validation"))
        assert len(trs) == len(vas) == 3
        for t, v in zip(trs, vas):
            assert not set(train.group_id.iloc[data[t]]) & set(train.group_id.iloc[data[v]])
