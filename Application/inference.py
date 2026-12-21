"""SmartTicket-NLP | Inference engine used by the Streamlit application and the tests.

The engine performs NO training and NO vectoriser fitting. It

1. cleans the ticket with the project's own cleaning function
   (``Preprocessing/Text_Cleaning_Safa.py::clean_text``),
2. tokenises / lemmatises / removes stop-words with the project's own spaCy configuration
   (``Preprocessing/Dataset_Preparation_Hadeel.py``: protected terms, lemma pins,
   placeholder protection, ``process_doc``),
3. derives the five numerical attributes exactly as ``Feature Engineering/03_Additional_Feature_Engineering_Remas.py``,
4. applies the TF-IDF vectoriser and (Priority only) the StandardScaler that were fitted on the
   TRAINING data and stored inside the saved model bundles, and
5. predicts with the model that the cross-validation selection froze
   (``Models/Model_Comparison/cv_selection.json``).

Because the team's own modules are loaded from their original files, the preprocessing used at
inference time is, by construction, the preprocessing used at training time.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
NUMERIC_COLUMNS = ["word_count", "char_count", "subject_length", "body_length", "has_subject"]

# Model-name -> artifact path template (same table as Evaluation/evaluate_models.py)
ARTIFACTS = {
    "Logistic Regression": "Models/Model_One/artifacts/best_{target}_logistic_regression.joblib",
    "Linear SVM": "Models/Model_Two/best_{target}_linear_svc.joblib",
    "Multinomial Naive Bayes": "Models/Model_Three/models/best_{target}_multinomial_nb.joblib",
    "Random Forest": "Models/Random_Forest/best_{target}_model.joblib",
}


def _load_module(path: Path, name: str):
    """Load one of the team's scripts as a module by file path (all have __main__ guards)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class TargetModel:
    target: str
    model_name: str
    artifact: Path
    model: object
    vectorizer: object
    scaler: object
    numeric_columns: list
    classes: list
    n_features: int
    kind: str = field(default="bundle")

    def feature_matrix(self, processed_text: str, numeric: dict):
        text_matrix = self.vectorizer.transform([processed_text])
        if self.numeric_columns:
            values = np.array([[float(numeric[c]) for c in self.numeric_columns]], dtype=float)
            scaled = self.scaler.transform(values)
            matrix = sparse.hstack([text_matrix, sparse.csr_matrix(scaled)], format="csr")
        else:
            matrix = text_matrix
        if matrix.shape[1] != self.n_features:
            raise ValueError(f"{self.target}: feature dimension {matrix.shape[1]} != model expects {self.n_features}")
        return matrix


def load_target_model(target: str, model_name: str) -> TargetModel:
    path = ROOT / ARTIFACTS[model_name].format(target=target)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = joblib.load(path)
    if isinstance(obj, dict):                       # Logistic Regression / SVM / Naive Bayes bundles
        model, vec, scaler = obj["model"], obj["vectorizer"], obj["scaler"]
        cols = list(obj["numeric_columns"])
        kind = "bundle"
    else:                                           # Random Forest sklearn Pipeline
        ft = obj.named_steps["features"]
        model = obj.named_steps["classifier"]
        vec = ft.named_transformers_["text"]
        scaler = ft.named_transformers_.get("numeric")
        cols = list(ft.transformers_[1][2]) if len(ft.transformers_) > 1 and scaler not in (None, "drop") else []
        kind = "pipeline"
    return TargetModel(target, model_name, path, model, vec, scaler, cols,
                       [str(c) for c in model.classes_], int(model.n_features_in_), kind)


def selected_models() -> dict:
    """Winners frozen by cross-validation (Models/Model_Comparison/cv_selection.json)."""
    data = json.loads((ROOT / "Models/Model_Comparison/cv_selection.json").read_text(encoding="utf-8"))
    return data["winners"]


class TicketPredictor:
    def __init__(self, queue_model: str | None = None, priority_model: str | None = None):
        winners = selected_models()
        self.queue = load_target_model("queue", queue_model or winners["queue"])
        self.priority = load_target_model("priority", priority_model or winners["priority"])
        # --- the team's own preprocessing code -------------------------------------------------
        cleaning = _load_module(ROOT / "Preprocessing/Text_Cleaning_Safa.py", "st_text_cleaning_safa")
        prep = _load_module(ROOT / "Preprocessing/Dataset_Preparation_Hadeel.py", "st_dataset_preparation_hadeel")
        self._clean = cleaning.clean_text
        self._process_doc = prep.process_doc
        self._nlp = prep.load_spacy_pipeline()
        self._stopwords = prep.build_stopword_set(self._nlp)

    # ----------------------------------------------------------------------------------------
    def preprocess(self, subject: str, body: str) -> dict:
        subject = "" if subject is None or (isinstance(subject, float) and subject != subject) else str(subject)
        body = "" if body is None or (isinstance(body, float) and body != body) else str(body)
        cleaned_subject = self._clean(subject)
        cleaned_body = self._clean(body)
        cleaned_text = (cleaned_subject + " " + cleaned_body).strip()
        doc = self._nlp(cleaned_text if cleaned_text else "")
        tokens, lemmas, processed = self._process_doc(doc, self._stopwords)
        processed_text = " ".join(processed)
        # The training data stores line breaks as the literal two characters "\n"; keep the length
        # attribute comparable by encoding real line breaks the same way.
        subject_len_src = subject.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")
        body_len_src = body.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")
        numeric = {
            "word_count": len(processed_text.split()),
            "char_count": len(processed_text),
            "subject_length": len(subject_len_src.strip()),
            "body_length": len(body_len_src.strip()),
            "has_subject": 1 if subject_len_src.strip() else 0,
        }
        return {"cleaned_text": cleaned_text, "tokens": tokens, "lemmatized_text": " ".join(lemmas),
                "processed_text": processed_text, "numeric": numeric}

    @staticmethod
    def _scores(tm: TargetModel, matrix) -> dict:
        model = tm.model
        if hasattr(model, "predict_proba"):
            values = model.predict_proba(matrix)[0]
            kind = "probability"
        else:
            raw = np.asarray(model.decision_function(matrix))[0]
            e = np.exp(raw - raw.max())
            values = e / e.sum()
            kind = "relative score (softmax of SVM margins; not a calibrated probability)"
        order = np.argsort(values)[::-1]
        return {"kind": kind, "ranked": [(tm.classes[i], float(values[i])) for i in order]}

    def predict(self, subject: str, body: str) -> dict:
        if not (str(subject or "").strip() or str(body or "").strip()):
            raise ValueError("Please provide a ticket subject and/or description.")
        prep = self.preprocess(subject, body)
        if not prep["processed_text"].strip():
            raise ValueError("After preprocessing the ticket contains no usable words; please add more text.")
        out = {"preprocessing": prep}
        for tm in (self.queue, self.priority):
            matrix = tm.feature_matrix(prep["processed_text"], prep["numeric"])
            label = str(tm.model.predict(matrix)[0])
            scores = self._scores(tm, matrix)
            out[tm.target] = {"label": label, "model": tm.model_name, "n_features": int(matrix.shape[1]),
                              "scores": scores}
        return out
