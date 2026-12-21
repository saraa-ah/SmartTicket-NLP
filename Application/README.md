# SmartTicket AI — Streamlit Web Application

A lightweight Streamlit web application for demonstrating the trained **SmartTicket-NLP** support ticket classification system. It reuses the repository's canonical trained models without retraining and replicates the exact training-time preprocessing and feature extraction pipeline.

## Models Used

Selected strictly by 3-fold stratified group-aware cross-validation (`Models/Model_Comparison/cv_selection.json`) and verified against `Evaluation/evaluation_manifest.json`:

| Target | Selected Model | Saved Artifact | Feature Configuration | CV Macro F1 | Held-Out Test Accuracy | Held-Out Test Macro F1 |
|---|---|---|---|---:|---:|---:|
| **Queue (Department)** | Linear SVM (`LinearSVC`, `C=1.0`) | `Models/Model_Two/best_queue_linear_svc.joblib` | Unigram + Bigram TF-IDF (`47,713` features) | `0.335497` | `0.393752` | `0.353764` |
| **Priority** | Logistic Regression (`C=1.0`) | `Models/Model_One/artifacts/best_priority_logistic_regression.joblib` | Unigram + Bigram TF-IDF + 5 `StandardScaler` numerical features (`47,718` features) | `0.424202` | `0.451846` | `0.433717` |

- **Probability reporting:** `LogisticRegression` natively exposes `predict_proba` for Priority; `LinearSVC` does not produce calibrated probabilities, so raw SVM decision margins are never displayed as probabilities.

## Application Files

- `Application/predictor.py` — Exact Stage 3 cleaning, Stage 4 spaCy (`en_core_web_sm`) processing, Task 3 numerical feature extraction (`word_count`, `char_count`, `subject_length`, `body_length`, `has_subject`), SHA-256 artifact integrity checks, feature-dimension checks, and transform-only inference.
- `Application/app.py` — Responsive Streamlit UI (`SmartTicket AI`) with subject/description inputs, demo tickets, input validation, loading indicator, color-coded priority badge, Priority class probabilities, preprocessing inspection panel, and verified evaluation metrics.
- `Application/requirements.txt` — Pinned dependencies aligned with the repository's validated Python 3.13 / `scikit-learn 1.9.1` runtime plus Streamlit.

## Installation & Startup (Windows PowerShell)

Run all commands from the **SmartTicket-NLP repository root**. Select **Python 3.13** before creating the virtual environment so serialized `scikit-learn 1.9.1` and `spaCy 3.8.18` wheels match the validated project environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r Application/requirements.txt
python -m streamlit run Application/app.py
```

*(If `py -3.13` is not registered in the Windows Python Launcher, invoke your Python 3.13 executable directly, e.g. `& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv`.)*

### Linux / WSL

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r Application/requirements.txt
python -m streamlit run Application/app.py
```

## Integrity & Compatibility Notes

- At startup, `predictor.py` verifies the raw-byte SHA-256 checksum of both `.joblib` model artifacts against `Evaluation/evaluation_manifest.json` and surfaces any `InconsistentVersionWarning` raised by `scikit-learn`.
- Relative paths are resolved from `Application/predictor.py`, allowing the application to run portably on another computer from the repository root.
- This is an academic demonstration application built on experimentally evaluated classical NLP models; it is not production-ready.

