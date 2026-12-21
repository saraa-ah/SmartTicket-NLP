"""SmartTicket-NLP | Streamlit application.

Enter a ticket Subject and Description; the app shows the predicted Queue (department) and
Priority using the project's real trained models and saved preprocessing artifacts.

Run from the project root:   streamlit run Application/app.py
(or use run_app_windows.ps1)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

st.set_page_config(page_title="SmartTicket-NLP", page_icon="🎫", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1180px;}
      .st-hero {background: linear-gradient(120deg,#0f2a43 0%,#1b4f72 55%,#117a8b 100%);
                color:#fff; padding:1.6rem 2rem; border-radius:14px; margin-bottom:1.2rem;}
      .st-hero h1 {margin:0; font-size:2.1rem; color:#fff;}
      .st-hero p {margin:.35rem 0 0 0; opacity:.92; font-size:1.02rem;}
      .st-card {border:1px solid rgba(128,128,128,.28); border-radius:14px; padding:1.1rem 1.3rem;}
      .st-label {text-transform:uppercase; letter-spacing:.08em; font-size:.74rem; opacity:.7;}
      .st-value {font-size:1.85rem; font-weight:700; line-height:1.2; margin:.15rem 0 .2rem 0;}
      .st-meta {font-size:.82rem; opacity:.75;}
    </style>
    <div class="st-hero"><h1>SmartTicket-NLP</h1>
    <p>Smart ticket routing &amp; classification &middot; predicts the support <b>queue</b> and the <b>priority</b> of a ticket.</p></div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained models, TF-IDF vectorisers and spaCy pipeline ...")
def get_predictor():
    from inference import TicketPredictor
    return TicketPredictor()


@st.cache_data(show_spinner=False)
def load_examples() -> pd.DataFrame | None:
    path = ROOT / "Data" / "Processed" / "test_Hadeel_model_ready.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path, usecols=["source_row_id", "subject", "body", "queue", "priority"])
    return df.sample(n=min(200, len(df)), random_state=42).reset_index(drop=True)


try:
    predictor = get_predictor()
except Exception as exc:  # noqa: BLE001
    st.error("The models or preprocessing resources could not be loaded.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.info("Check the environment with `python validate_environment.py` and verify that the trained "
            "artifacts under `Models/` exist (run `run_pipeline_windows.ps1` to regenerate them).")
    st.stop()

examples = load_examples()

with st.sidebar:
    st.header("About the models")
    st.markdown(
        f"**Queue model:** {predictor.queue.model_name}  \n"
        f"features: {predictor.queue.n_features:,} (TF-IDF 1-2 grams)  \n"
        f"**Priority model:** {predictor.priority.model_name}  \n"
        f"features: {predictor.priority.n_features:,} (TF-IDF + 5 numeric)"
    )
    st.caption("The model for each target is the one frozen by cross-validation "
               "(`Models/Model_Comparison/cv_selection.json`). Nothing is trained or fitted at prediction time.")
    st.markdown("**Held-out test Macro-F1** (3,873 tickets)")
    ev = ROOT / "Evaluation" / "test_comparison.csv"
    if ev.is_file():
        t = pd.read_csv(ev)
        sel = {"queue": predictor.queue.model_name, "priority": predictor.priority.model_name}
        for target, name in sel.items():
            row = t[(t["target"] == target) & (t["model"] == name)]
            if not row.empty:
                st.write(f"{target.title()} - {name}: **{float(row.iloc[0]['macro_f1']):.3f}**")
    st.caption("Performance is modest (the labels overlap heavily); treat predictions as decision support, not ground truth.")

if "subject" not in st.session_state:
    st.session_state.subject = ""
    st.session_state.body = ""
    st.session_state.truth = None

left, right = st.columns([1.15, 1])
with left:
    st.subheader("Ticket")
    if examples is not None and st.button("Load a random real ticket from the held-out test set"):
        row = examples.sample(1).iloc[0]
        st.session_state.subject = "" if pd.isna(row["subject"]) else str(row["subject"])
        st.session_state.body = str(row["body"]).replace("\\n", "\n")
        st.session_state.truth = (row["queue"], row["priority"], int(row["source_row_id"]))
    subject = st.text_input("Ticket Subject", key="subject", placeholder="e.g. Cannot access my invoice")
    body = st.text_area("Ticket Description", key="body", height=220,
                        placeholder="Describe the problem in English ...")
    go = st.button("Predict queue and priority", type="primary", width="stretch")

with right:
    st.subheader("Prediction")
    if go:
        try:
            result = predictor.predict(subject, body)
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
        else:
            c1, c2 = st.columns(2)
            for col, key, title in ((c1, "queue", "Predicted Queue"), (c2, "priority", "Predicted Priority")):
                r = result[key]
                top = r["scores"]["ranked"][0][1]
                col.markdown(
                    f'<div class="st-card"><div class="st-label">{title}</div>'
                    f'<div class="st-value">{r["label"]}</div>'
                    f'<div class="st-meta">{r["model"]} &middot; top score {top:.2f}</div></div>',
                    unsafe_allow_html=True)
            truth = st.session_state.get("truth")
            if truth and subject == st.session_state.subject:
                st.caption(f"Dataset label for ticket {truth[2]}: queue = {truth[0]}, priority = {truth[1]}")
            with st.expander("Ranked scores"):
                for key in ("queue", "priority"):
                    s = result[key]["scores"]
                    st.markdown(f"**{key.title()}** - _{s['kind']}_")
                    st.dataframe(pd.DataFrame(s["ranked"], columns=["class", "score"]),
                                 hide_index=True, width="stretch")
            with st.expander("Preprocessing applied (same code as training)"):
                p = result["preprocessing"]
                st.markdown("**Cleaned text**"); st.code(p["cleaned_text"] or "(empty)", language=None)
                st.markdown("**Processed text (model input)**"); st.code(p["processed_text"], language=None)
                st.markdown("**Numerical features**"); st.json(p["numeric"])
            if len(result["preprocessing"]["processed_text"].split()) < 4:
                st.info("Very short tickets give unreliable predictions.")
    else:
        st.info("Enter a subject and description (English), then press **Predict**.")

st.divider()
st.caption("Academic project - SmartTicket-NLP. English-language tickets only: the training data was filtered "
           "to English. Predictions are produced by the saved scikit-learn models; no data leaves this machine.")
