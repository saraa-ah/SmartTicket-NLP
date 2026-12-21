"""SmartTicket AI — Inference and Preprocessing Engine.

Replicates the exact Stage 3 text cleaning, Stage 4 spaCy NLP processing, and
Task 3 numerical feature extraction used to train the canonical SmartTicket-NLP
models, and executes inference using the saved trained artifacts without
refitting any vectorizer, scaler, or classifier.

Selected canonical models (verified against Models/Model_Comparison/cv_selection.json
and Evaluation/evaluation_manifest.json):
- Queue (Department): Models/Model_Two/best_queue_linear_svc.joblib (LinearSVC)
- Priority: Models/Model_One/artifacts/best_priority_logistic_regression.joblib (LogisticRegression)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import platform
import re
import time
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import sklearn
from sklearn.exceptions import InconsistentVersionWarning


# ============================================================================
# 1. REPOSITORY PATHS (relative to this module; portable across machines)
# ============================================================================

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent

QUEUE_MODEL_REL = Path("Models/Model_Two/best_queue_linear_svc.joblib")
PRIORITY_MODEL_REL = Path("Models/Model_One/artifacts/best_priority_logistic_regression.joblib")
EVAL_MANIFEST_REL = Path("Evaluation/evaluation_manifest.json")
CV_SELECTION_REL = Path("Models/Model_Comparison/cv_selection.json")
CV_COMPARISON_REL = Path("Models/Model_Comparison/cv_comparison.csv")
TEST_COMPARISON_REL = Path("Evaluation/test_comparison.csv")

EXPECTED_NUMERIC_COLUMNS = [
    "word_count",
    "char_count",
    "subject_length",
    "body_length",
    "has_subject",
]
EXPECTED_QUEUE_FEATURES = 47713
EXPECTED_PRIORITY_FEATURES = 47718
MAX_SUBJECT_CHARS = 500
MAX_DESCRIPTION_CHARS = 15000


# ============================================================================
# 2. EXACT STAGE 3 TEXT CLEANING (from Preprocessing/Text_Cleaning_Safa.py)
# ============================================================================

BR_RE = re.compile(r"<br\s*/?>")
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
ESCAPED_WHITESPACE_RE = re.compile(r"\\+[nrt]")
SPACE_RE = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    """Replicate Preprocessing/Text_Cleaning_Safa.py clean_text() verbatim."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""

    text = str(value).casefold()
    text = BR_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = ESCAPED_WHITESPACE_RE.sub(" ", text)
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = SPACE_RE.sub(" ", text).strip()
    return text


# ============================================================================
# 3. EXACT STAGE 4 SPACY NLP PROCESSING (from Preprocessing/Dataset_Preparation_Hadeel.py)
# ============================================================================

SPACY_MODEL = "en_core_web_sm"
SPACY_DISABLE = ("parser", "ner")

PLACEHOLDER_RE = re.compile(r"<[a-z_]+>")
IDENTIFIER_CHARS_RE = re.compile(r"[\d_\-/.\\@#:+]")
KEEP_PUNCTUATION_IN_PROCESSED = {"?", "!"}

PROTECTED_NEGATION = {
    "no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither",
    "nor", "without", "cannot", "n't", "n\u2019t", "nt",
}
PROTECTED_INTENT_AND_MODALITY = {
    "please", "can", "could", "would", "should", "must", "will", "may",
    "might", "need", "want", "if", "unless", "whether", "because", "but",
    "however", "although", "instead", "only", "else",
}
PROTECTED_URGENCY_AND_TIME = {
    "now", "already", "still", "yet", "again", "always", "once", "ever",
    "before", "after", "until", "during", "since", "first", "last", "next",
    "often", "sometimes", "soon", "immediately", "anymore", "serious",
}
PROTECTED_TROUBLESHOOTING = {
    "up", "down", "off", "out", "back", "over", "under", "through",
    "between", "within", "across", "via", "per", "too", "very", "enough",
    "full", "keep", "make", "become", "seem", "several", "many", "much",
    "more", "most", "less", "few", "all", "any", "every", "each", "both",
    "other", "another", "same", "such", "why", "how", "what", "when",
    "where", "which", "who", "whom",
}
PROTECTED_DOMAIN_TERMS = {
    "call", "show", "name", "use", "used", "using", "uses",
    "move", "amount", "top", "bottom", "front", "side", "empty",
}
PROTECTED_TERMS = (
    PROTECTED_NEGATION
    | PROTECTED_INTENT_AND_MODALITY
    | PROTECTED_URGENCY_AND_TIME
    | PROTECTED_TROUBLESHOOTING
    | PROTECTED_DOMAIN_TERMS
)


def load_spacy_pipeline():
    """Load en_core_web_sm with the exact SmartTicket-NLP custom components."""
    try:
        import spacy
        from spacy.language import Language
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is not installed in the active Python environment. "
            "Install Application/requirements.txt using Python 3.13."
        ) from exc

    try:
        nlp = spacy.load(SPACY_MODEL, disable=list(SPACY_DISABLE))
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{SPACY_MODEL}' is not installed. "
            "Install Application/requirements.txt to download the pinned wheel."
        ) from exc

    lemma_pin_component = "smartticket_lemma_pins"
    if not Language.has_factory(lemma_pin_component):
        @Language.component(lemma_pin_component)
        def smartticket_lemma_pins(doc):
            for token in doc:
                if token.lower_ == "data" and token.lemma_ != "data":
                    token.lemma_ = "data"
            return doc

    placeholder_component = "smartticket_protect_placeholders"
    if not Language.has_factory(placeholder_component):
        @Language.component(placeholder_component)
        def smartticket_protect_placeholders(doc):
            spans = []
            for match in PLACEHOLDER_RE.finditer(doc.text):
                span = doc.char_span(match.start(), match.end(), alignment_mode="expand")
                if span is not None and len(span) > 1:
                    spans.append(span)
            if spans:
                with doc.retokenize() as retokenizer:
                    for span in spans:
                        retokenizer.merge(span, attrs={"LEMMA": span.text})
            return doc

    if placeholder_component not in nlp.pipe_names:
        nlp.add_pipe(placeholder_component, first=True)
    if lemma_pin_component not in nlp.pipe_names:
        nlp.add_pipe(lemma_pin_component, after="lemmatizer")

    stopwords = {w.lower() for w in nlp.Defaults.stop_words} - {
        p.lower() for p in PROTECTED_TERMS
    }
    return nlp, stopwords


def _is_placeholder(text: str) -> bool:
    return PLACEHOLDER_RE.fullmatch(text) is not None


def _choose_lemma(token) -> str:
    surface = token.text.lower()
    if _is_placeholder(surface):
        return surface
    if IDENTIFIER_CHARS_RE.search(surface):
        return surface
    lemma = (token.lemma_ or "").strip().lower()
    return lemma if lemma else surface


def process_cleaned_text(cleaned_text: str, nlp, stopwords: set[str]) -> str:
    """Replicate Preprocessing/Dataset_Preparation_Hadeel.py process_doc() verbatim."""
    doc = nlp(cleaned_text)
    processed: list[str] = []
    for token in doc:
        if token.is_space:
            continue
        surface = token.text
        lemma = _choose_lemma(token)
        lower = surface.lower()
        if _is_placeholder(lower):
            processed.append(lower)
        elif token.is_punct or all(not ch.isalnum() for ch in lower):
            if lower in KEEP_PUNCTUATION_IN_PROCESSED:
                processed.append(lower)
        elif lower in PROTECTED_TERMS or lemma in PROTECTED_TERMS:
            processed.append(lemma if lemma in PROTECTED_TERMS else lower)
        elif lower in stopwords or lemma in stopwords:
            continue
        else:
            processed.append(lemma)
    return " ".join(processed)


# ============================================================================
# 4. EXACT TASK 3 NUMERICAL FEATURES (from Feature Engineering/03_Additional_Feature_Engineering_Remas.py)
# ============================================================================

def extract_numerical_features(
    raw_subject: str,
    raw_body: str,
    processed_text: str,
) -> dict[str, int]:
    """Compute the exact 5 numerical features in canonical column order."""
    subj_trimmed = (raw_subject or "").strip()
    body_trimmed = (raw_body or "").strip()
    return {
        "word_count": len(processed_text.split()),
        "char_count": len(processed_text),
        "subject_length": len(subj_trimmed),
        "body_length": len(body_trimmed),
        "has_subject": 1 if subj_trimmed else 0,
    }


# ============================================================================
# 5. DATA STRUCTURES & INTEGRITY VERIFICATION
# ============================================================================

@dataclass
class ArtifactAudit:
    target: str
    model_name: str
    relative_path: str
    n_features: int
    ngram_range: tuple[int, int]
    scaler_type: str
    numeric_columns: list[str]
    classes: list[str]
    supports_probabilities: bool
    actual_sha256: str
    expected_sha256: str | None
    sha256_verified: bool
    version_warnings: list[str] = field(default_factory=list)


@dataclass
class ModelMetrics:
    target: str
    model_name: str
    selected_config: str
    cv_macro_f1: float
    cv_macro_f1_std: float
    test_accuracy: float
    test_macro_precision: float
    test_macro_recall: float
    test_macro_f1: float
    test_weighted_f1: float


@dataclass
class PredictionResult:
    predicted_queue: str
    predicted_priority: str
    priority_probabilities: dict[str, float]
    queue_supports_probabilities: bool
    cleaned_subject: str
    cleaned_body: str
    cleaned_text: str
    processed_text: str
    numerical_features: dict[str, int]
    queue_feature_dim: int
    priority_feature_dim: int
    matched_tfidf_terms: int
    inference_time_ms: float
    warnings: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_ticket_input(subject: str, description: str) -> tuple[str, str]:
    """Validate user inputs before preprocessing and inference."""
    if not isinstance(subject, str) or not isinstance(description, str):
        raise ValueError("Ticket subject and description must be text strings.")

    subj_clean = subject.strip()
    desc_clean = description.strip()

    if not desc_clean:
        raise ValueError(
            "Please enter a ticket description before classifying. "
            "A non-empty description is required."
        )

    if len(desc_clean) < 10 or len(desc_clean.split()) < 2:
        raise ValueError(
            "The ticket description is too short to classify reliably. "
            "Please provide at least a brief sentence describing the issue."
        )

    if len(subj_clean) > MAX_SUBJECT_CHARS:
        raise ValueError(
            f"Ticket subject exceeds the maximum allowed length ({MAX_SUBJECT_CHARS} characters)."
        )

    if len(desc_clean) > MAX_DESCRIPTION_CHARS:
        raise ValueError(
            f"Ticket description exceeds the maximum allowed length ({MAX_DESCRIPTION_CHARS:,} characters)."
        )

    return subject, description


# ============================================================================
# 6. PREDICTOR CLASS
# ============================================================================

class SmartTicketPredictor:
    """Loads, validates, and runs the canonical Queue and Priority models."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = (repo_root or REPO_ROOT).resolve()
        self.runtime_info = self._collect_runtime_info()
        self.manifest_data = self._load_json(self.repo_root / EVAL_MANIFEST_REL)
        self.cv_selection = self._load_json(self.repo_root / CV_SELECTION_REL)

        self._verify_selected_models_in_manifest()

        self.nlp, self.stopwords = load_spacy_pipeline()

        self.queue_bundle, self.queue_audit = self._load_and_validate_bundle(
            rel_path=QUEUE_MODEL_REL,
            expected_target="queue",
            expected_model_name="Linear SVM",
            expected_features=EXPECTED_QUEUE_FEATURES,
            expect_scaler=False,
        )
        self.priority_bundle, self.priority_audit = self._load_and_validate_bundle(
            rel_path=PRIORITY_MODEL_REL,
            expected_target="priority",
            expected_model_name="Logistic Regression",
            expected_features=EXPECTED_PRIORITY_FEATURES,
            expect_scaler=True,
        )

        self.metrics = self._load_verified_metrics()

    @staticmethod
    def _collect_runtime_info() -> dict[str, str]:
        spacy_ver = "not installed"
        en_model_ver = "not installed"
        try:
            import spacy
            spacy_ver = spacy.__version__
            try:
                import en_core_web_sm
                en_model_ver = en_core_web_sm.__version__
            except Exception:
                en_model_ver = "installed (version unavailable)"
        except Exception:
            pass
        return {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "spacy": spacy_ver,
            "en_core_web_sm": en_model_ver,
        }

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Required repository metadata file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _verify_selected_models_in_manifest(self) -> None:
        winners = self.cv_selection.get("winners", {})
        if winners.get("queue") != "Linear SVM" or winners.get("priority") != "Logistic Regression":
            raise ValueError(
                f"Unexpected CV winners in {CV_SELECTION_REL}: {winners}. "
                "Expected Queue='Linear SVM' and Priority='Logistic Regression'."
            )

    def _expected_artifact_sha256(self, rel_posix: str) -> str | None:
        for entry in self.manifest_data.get("artifacts", []):
            if entry.get("artifact") == rel_posix:
                return entry.get("artifact_sha256")
        return None

    def _load_and_validate_bundle(
        self,
        rel_path: Path,
        expected_target: str,
        expected_model_name: str,
        expected_features: int,
        expect_scaler: bool,
    ) -> tuple[dict[str, Any], ArtifactAudit]:
        full_path = self.repo_root / rel_path
        if not full_path.is_file():
            raise FileNotFoundError(f"Trained model artifact not found: {full_path}")

        rel_posix = rel_path.as_posix()
        actual_sha = sha256_file(full_path)
        expected_sha = self._expected_artifact_sha256(rel_posix)
        sha_verified = expected_sha is not None and actual_sha == expected_sha
        if not sha_verified:
            raise ValueError(
                f"SHA-256 integrity check FAILED for {rel_posix}. "
                f"Expected {expected_sha}, got {actual_sha}."
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = joblib.load(full_path)

        version_warnings = [
            f"{w.category.__name__}: {w.message}"
            for w in caught
            if issubclass(w.category, InconsistentVersionWarning)
        ]

        required_keys = {"target", "vectorizer", "scaler", "model", "numeric_columns"}
        if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
            raise ValueError(f"Invalid artifact structure in {rel_posix}.")

        if bundle["target"] != expected_target:
            raise ValueError(
                f"Artifact {rel_posix} target mismatch: expected '{expected_target}', "
                f"got '{bundle['target']}'."
            )

        vectorizer = bundle["vectorizer"]
        scaler = bundle["scaler"]
        model = bundle["model"]
        numeric_cols = list(bundle["numeric_columns"])

        ngram_range = tuple(vectorizer.get_params().get("ngram_range", ()))
        if ngram_range != (1, 2):
            raise ValueError(
                f"Unexpected n-gram range in {rel_posix}: expected (1, 2), got {ngram_range}."
            )

        if expect_scaler:
            if scaler is None:
                raise ValueError(f"Expected fitted scaler in {rel_posix}, found None.")
            if numeric_cols != EXPECTED_NUMERIC_COLUMNS:
                raise ValueError(
                    f"Numerical column order mismatch in {rel_posix}: "
                    f"expected {EXPECTED_NUMERIC_COLUMNS}, got {numeric_cols}."
                )
            if getattr(scaler, "n_features_in_", None) != len(EXPECTED_NUMERIC_COLUMNS):
                raise ValueError(f"Unexpected scaler input dimension in {rel_posix}.")
        else:
            if scaler is not None or numeric_cols:
                raise ValueError(
                    f"Expected text-only configuration without scaler for {rel_posix}."
                )

        n_features = int(model.n_features_in_)
        if n_features != expected_features:
            raise ValueError(
                f"Model feature dimension mismatch in {rel_posix}: "
                f"expected {expected_features}, got {n_features}."
            )

        vocab_size = len(vectorizer.vocabulary_)
        expected_vocab = expected_features - (len(EXPECTED_NUMERIC_COLUMNS) if expect_scaler else 0)
        if vocab_size != expected_vocab:
            raise ValueError(
                f"TF-IDF vocabulary size mismatch in {rel_posix}: "
                f"expected {expected_vocab}, got {vocab_size}."
            )

        audit = ArtifactAudit(
            target=expected_target,
            model_name=expected_model_name,
            relative_path=rel_posix,
            n_features=n_features,
            ngram_range=ngram_range,
            scaler_type=type(scaler).__name__ if scaler is not None else "None (text-only)",
            numeric_columns=numeric_cols,
            classes=[str(c) for c in model.classes_],
            supports_probabilities=hasattr(model, "predict_proba"),
            actual_sha256=actual_sha,
            expected_sha256=expected_sha,
            sha256_verified=sha_verified,
            version_warnings=version_warnings,
        )
        return bundle, audit

    def _load_verified_metrics(self) -> dict[str, ModelMetrics]:
        cv_df = pd.read_csv(self.repo_root / CV_COMPARISON_REL)
        test_df = pd.read_csv(self.repo_root / TEST_COMPARISON_REL)

        out: dict[str, ModelMetrics] = {}
        for target, model_name in [
            ("queue", "Linear SVM"),
            ("priority", "Logistic Regression"),
        ]:
            cv_row = cv_df[(cv_df["target"] == target) & (cv_df["model"] == model_name)]
            test_row = test_df[(test_df["target"] == target) & (test_df["model"] == model_name)]
            if cv_row.empty or test_row.empty:
                raise ValueError(f"Missing verified metrics for {target} / {model_name}.")
            c = cv_row.iloc[0]
            t = test_row.iloc[0]
            out[target] = ModelMetrics(
                target=target,
                model_name=model_name,
                selected_config=str(c["selected_config"]),
                cv_macro_f1=float(c["mean_macro_f1"]),
                cv_macro_f1_std=float(c["std_macro_f1"]),
                test_accuracy=float(t["accuracy"]),
                test_macro_precision=float(t["macro_precision"]),
                test_macro_recall=float(t["macro_recall"]),
                test_macro_f1=float(t["macro_f1"]),
                test_weighted_f1=float(t["weighted_f1"]),
            )
        return out

    def preprocess(self, subject: str, description: str) -> dict[str, Any]:
        """Run exact Stage 3 cleaning, Stage 4 spaCy processing, and Task 3 features."""
        cleaned_subject = clean_text(subject)
        cleaned_body = clean_text(description)
        cleaned_text = f"{cleaned_subject} {cleaned_body}".strip()
        processed_text = process_cleaned_text(cleaned_text, self.nlp, self.stopwords)
        numerical_features = extract_numerical_features(subject, description, processed_text)
        return {
            "cleaned_subject": cleaned_subject,
            "cleaned_body": cleaned_body,
            "cleaned_text": cleaned_text,
            "processed_text": processed_text,
            "numerical_features": numerical_features,
        }

    def predict(self, subject: str, description: str) -> PredictionResult:
        """Validate, preprocess, transform (transform-only), and classify one ticket."""
        started = time.perf_counter()
        raw_subject, raw_description = validate_ticket_input(subject, description)

        prep = self.preprocess(raw_subject, raw_description)
        processed_text = prep["processed_text"]
        if not processed_text.strip() or not any(ch.isalnum() for ch in processed_text):
            raise ValueError(
                "No meaningful alphanumeric tokens remained after preprocessing (for example, "
                "the input contained only URLs, email addresses, punctuation, or stopwords). "
                "Please enter a descriptive English support ticket."
            )

        prediction_warnings: list[str] = []
        if not raw_subject.strip():
            prediction_warnings.append(
                "No subject was provided (has_subject = 0). Classification is based on the ticket description."
            )

        # Queue inference (Linear SVM — TF-IDF unigrams + bigrams only, transform-only)
        q_vec = self.queue_bundle["vectorizer"]
        q_model = self.queue_bundle["model"]
        X_queue = q_vec.transform([processed_text])
        if X_queue.shape[1] != q_model.n_features_in_:
            raise ValueError(
                f"Queue feature dimension mismatch: transformed {X_queue.shape[1]}, "
                f"expected {q_model.n_features_in_}."
            )
        matched_terms = int(X_queue.nnz)
        if matched_terms == 0:
            prediction_warnings.append(
                "None of the processed words matched the trained English TF-IDF vocabulary. "
                "Ensure the ticket is written in English with clear technical or support terms."
            )
        predicted_queue = str(q_model.predict(X_queue)[0])

        # Priority inference (Logistic Regression — TF-IDF + 5 StandardScaler numerical features)
        p_vec = self.priority_bundle["vectorizer"]
        p_scaler = self.priority_bundle["scaler"]
        p_model = self.priority_bundle["model"]
        p_cols = self.priority_bundle["numeric_columns"]

        X_prio_text = p_vec.transform([processed_text])
        num_vector = np.array(
            [[prep["numerical_features"][col] for col in p_cols]],
            dtype=float,
        )
        if not np.isfinite(num_vector).all():
            raise ValueError("Extracted numerical features contain non-finite values.")
        X_prio_num = p_scaler.transform(num_vector)
        X_priority = sparse.hstack([X_prio_text, sparse.csr_matrix(X_prio_num)], format="csr")
        if X_priority.shape[1] != p_model.n_features_in_:
            raise ValueError(
                f"Priority feature dimension mismatch: transformed {X_priority.shape[1]}, "
                f"expected {p_model.n_features_in_}."
            )

        predicted_priority = str(p_model.predict(X_priority)[0])
        raw_probs = p_model.predict_proba(X_priority)[0]
        priority_probabilities = {
            str(cls): float(prob)
            for cls, prob in zip(p_model.classes_, raw_probs)
        }

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return PredictionResult(
            predicted_queue=predicted_queue,
            predicted_priority=predicted_priority,
            priority_probabilities=priority_probabilities,
            queue_supports_probabilities=False,
            cleaned_subject=prep["cleaned_subject"],
            cleaned_body=prep["cleaned_body"],
            cleaned_text=prep["cleaned_text"],
            processed_text=processed_text,
            numerical_features=prep["numerical_features"],
            queue_feature_dim=int(X_queue.shape[1]),
            priority_feature_dim=int(X_priority.shape[1]),
            matched_tfidf_terms=matched_terms,
            inference_time_ms=elapsed_ms,
            warnings=prediction_warnings,
        )

