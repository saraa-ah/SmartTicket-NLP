"""Application inference engine: real predictions with real artifacts."""
import pytest

QUEUES = {"Billing and Payments", "Customer Service", "General Inquiry", "Human Resources", "IT Support",
          "Product Support", "Returns and Exchanges", "Sales and Pre-Sales", "Service Outages and Maintenance",
          "Technical Support"}


def test_predictions_on_real_dataset_tickets(predictor, test):
    for r in test.sample(25, random_state=11).itertuples():
        out = predictor.predict(r.subject if isinstance(r.subject, str) else "", r.body)
        assert out["queue"]["label"] in QUEUES
        assert out["priority"]["label"] in {"low", "medium", "high"}
        assert out["queue"]["n_features"] == 47712 and out["priority"]["n_features"] == 47717


def test_predict_does_not_fit_anything(predictor):
    before = (len(predictor.queue.vectorizer.vocabulary_), predictor.queue.vectorizer.idf_.copy(),
              predictor.priority.scaler.mean_.copy())
    predictor.predict("Brand new words zzyzx", "qwertyuiop flarbnitz unseenterm refund invoice")
    assert len(predictor.queue.vectorizer.vocabulary_) == before[0]
    assert (predictor.queue.vectorizer.idf_ == before[1]).all()
    assert (predictor.priority.scaler.mean_ == before[2]).all()


def test_predictions_are_deterministic(predictor):
    a = predictor.predict("Cannot log in", "I forgot my password and cannot access my account.")
    b = predictor.predict("Cannot log in", "I forgot my password and cannot access my account.")
    assert a["queue"]["label"] == b["queue"]["label"] and a["priority"]["label"] == b["priority"]["label"]


def test_billing_ticket_is_routed_to_billing(predictor):
    out = predictor.predict("Charged twice", "I was charged twice for my last payment and the invoice amount is wrong. Please refund the duplicate charge.")
    assert out["queue"]["label"] == "Billing and Payments"


def test_empty_input_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict("", "   ")


def test_feature_dimension_guard(predictor):
    tm = predictor.queue
    from scipy import sparse  # noqa: F401
    m = tm.feature_matrix("printer error", {})
    assert m.shape == (1, 47712)
