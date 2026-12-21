"""SmartTicket AI — Streamlit Web Application.

Run from the repository root:
    python -m streamlit run Application/app.py
"""

from __future__ import annotations

import html
from pathlib import Path
import sys

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
STYLES_PATH = APP_DIR / "styles.css"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from predictor import PredictionResult, SmartTicketPredictor  # noqa: E402


# ============================================================================
# 1. EXAMPLE TICKETS & PRIORITY STYLING METADATA
# ============================================================================

EXAMPLE_TICKETS: list[dict[str, str]] = [
    {
        "label": "Billing & Invoice Inquiry",
        "subject": "Duplicate Charge on Monthly Subscription Invoice",
        "description": (
            "Hello support team, I noticed two identical charges on our latest monthly "
            "invoice for account billing. Could you please review our payment history, "
            "clarify the billing discrepancy, and issue a refund for the duplicate invoice charge?"
        ),
    },
    {
        "label": "Critical Service Outage",
        "subject": "Urgent: Production SaaS Platform Completely Offline",
        "description": (
            "Our production SaaS portal is experiencing a complete service outage right now "
            "and none of our team members can log in. The disruption started 20 minutes ago "
            "and is blocking critical customer operations. Please investigate immediately."
        ),
    },
    {
        "label": "Technical Software Crash",
        "subject": "Application Crashes After Security Update on Ubuntu 22.04",
        "description": (
            "After installing the latest software update on Ubuntu 22.04, the analytics tool "
            "crashes whenever we export data reports. Restarting the system and checking logs "
            "did not resolve the problem. Please advise on troubleshooting steps."
        ),
    },
    {
        "label": "Order Return Request",
        "subject": "Request to Return Defective Hardware Device",
        "description": (
            "I recently ordered a smart home sensor from your store, but the device arrived "
            "damaged and will not power on. I would like to request a return authorization "
            "and an exchange for a replacement unit as soon as possible."
        ),
    },
    {
        "label": "General Product Information",
        "subject": "Inquiry About Enterprise Integration Capabilities",
        "description": (
            "Hello, we are evaluating your platform for future use and would appreciate "
            "general information about available documentation, onboarding resources, and "
            "standard integration features for small teams. No urgent issue at this time."
        ),
    },
]

PRIORITY_STYLES: dict[str, dict[str, str]] = {
    "high": {
        "badge_class": "stai-priority-high",
        "card_class": "stai-card-priority-high",
        "bar_color": "#DC2626",
        "note": "High urgency — immediate escalation recommended.",
    },
    "medium": {
        "badge_class": "stai-priority-medium",
        "card_class": "stai-card-priority-medium",
        "bar_color": "#D97706",
        "note": "Standard urgency — handle within normal SLA queue.",
    },
    "low": {
        "badge_class": "stai-priority-low",
        "card_class": "stai-card-priority-low",
        "bar_color": "#16A34A",
        "note": "Low urgency — routine follow-up.",
    },
}


# ============================================================================
# 2. CACHED PREDICTOR, STYLES & SESSION STATE HELPERS
# ============================================================================

@st.cache_resource(show_spinner="Loading verified SmartTicket-NLP models and spaCy pipeline...")
def get_predictor() -> SmartTicketPredictor:
    return SmartTicketPredictor()


def _inject_styles() -> None:
    css = STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    st.session_state.setdefault("ticket_subject", "")
    st.session_state.setdefault("ticket_description", "")
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("last_error", None)


def _load_example(subject: str, description: str) -> None:
    st.session_state["ticket_subject"] = subject
    st.session_state["ticket_description"] = description
    st.session_state["last_result"] = None
    st.session_state["last_error"] = None


def _clear_form() -> None:
    st.session_state["ticket_subject"] = ""
    st.session_state["ticket_description"] = ""
    st.session_state["last_result"] = None
    st.session_state["last_error"] = None


def _render_html_table(
    headers: list[tuple[str, bool]],
    rows: list[list[tuple[str, bool, bool]]],
) -> str:
    """Build a theme-proof responsive HTML table.

    headers: list of (label, is_numeric)
    rows: list of row lists containing (cell_value, is_numeric, is_raw_html)
    """
    th_html = "".join(
        f'<th class="{"num" if is_num else ""}">{html.escape(label)}</th>'
        for label, is_num in headers
    )
    tr_parts = []
    for row in rows:
        tds = []
        for val, is_num, is_raw in row:
            content = val if is_raw else html.escape(val)
            tds.append(f'<td class="{"num" if is_num else ""}">{content}</td>')
        tr_parts.append(f"<tr>{''.join(tds)}</tr>")
    return (
        '<div class="stai-table-wrap">'
        '<table class="stai-table">'
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(tr_parts)}</tbody>"
        "</table>"
        "</div>"
    )


# ============================================================================
# 3. UI SECTIONS
# ============================================================================

def _render_sidebar(predictor: SmartTicketPredictor) -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="stai-sidebar-brand">
                <div class="stai-sidebar-title">SmartTicket AI</div>
                <div class="stai-sidebar-sub">SmartTicket-NLP Academic Demo</div>
            </div>
            <div class="stai-sidebar-section">Example Tickets</div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Select a sample ticket to populate the input form:")
        for idx, example in enumerate(EXAMPLE_TICKETS):
            st.button(
                example["label"],
                key=f"example_btn_{idx}",
                width="stretch",
                on_click=_load_example,
                args=(example["subject"], example["description"]),
            )

        st.divider()
        st.markdown(
            '<div class="stai-sidebar-section">Model &amp; Runtime Status</div>',
            unsafe_allow_html=True,
        )

        q_audit = predictor.queue_audit
        p_audit = predictor.priority_audit
        all_sha_ok = q_audit.sha256_verified and p_audit.sha256_verified
        version_warnings = q_audit.version_warnings + p_audit.version_warnings

        pills = []
        if all_sha_ok:
            pills.append('<span class="stai-pill stai-pill-ok">SHA-256 Verified (2/2)</span>')
        else:
            pills.append('<span class="stai-pill stai-pill-err">SHA-256 Mismatch</span>')

        if version_warnings:
            pills.append('<span class="stai-pill stai-pill-warn">Version Warning</span>')
        else:
            pills.append('<span class="stai-pill stai-pill-ok">sklearn Matched</span>')

        rt = predictor.runtime_info
        st.markdown(
            f"""
            <div class="stai-pill-row">{''.join(pills)}</div>
            <div class="stai-sidebar-card">
                <div class="stai-sidebar-kv">
                    <span class="stai-sidebar-k">Python</span>
                    <span class="stai-sidebar-v">{html.escape(rt['python'])}</span>
                </div>
                <div class="stai-sidebar-kv">
                    <span class="stai-sidebar-k">scikit-learn</span>
                    <span class="stai-sidebar-v">{html.escape(rt['scikit_learn'])}</span>
                </div>
                <div class="stai-sidebar-kv">
                    <span class="stai-sidebar-k">spaCy</span>
                    <span class="stai-sidebar-v">{html.escape(rt['spacy'])}</span>
                </div>
                <div class="stai-sidebar-kv">
                    <span class="stai-sidebar-k">en_core_web_sm</span>
                    <span class="stai-sidebar-v">{html.escape(rt['en_core_web_sm'])}</span>
                </div>
                <div class="stai-sidebar-kv">
                    <span class="stai-sidebar-k">Queue dims</span>
                    <span class="stai-sidebar-v">{q_audit.n_features:,}</span>
                </div>
                <div class="stai-sidebar-kv">
                    <span class="stai-sidebar-k">Priority dims</span>
                    <span class="stai-sidebar-v">{p_audit.n_features:,}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for warn in version_warnings:
            st.warning(warn)


def _render_prediction_results(result: PredictionResult) -> None:
    st.markdown('<div class="stai-section-title">Classification Results</div>', unsafe_allow_html=True)

    for warn in result.warnings:
        st.warning(warn)

    # Queue Prediction Card
    safe_queue = html.escape(result.predicted_queue)
    st.markdown(
        f"""
        <div class="stai-card stai-card-queue">
            <div class="stai-card-label">Predicted Department (Queue)</div>
            <div class="stai-card-value">{safe_queue}</div>
            <p class="stai-card-meta">
                Model: <strong>Linear SVM (LinearSVC, C=1.0)</strong> &bull;
                Input vector: <code>{result.queue_feature_dim:,}</code> TF-IDF features.<br/>
                <em>Probability score omitted: LinearSVC outputs raw margin scores rather than calibrated class probabilities.</em>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Priority Prediction Card with Color-Coded Indicator
    prio_key = result.predicted_priority.lower()
    style = PRIORITY_STYLES.get(
        prio_key,
        {
            "badge_class": "stai-priority-medium",
            "card_class": "stai-card-priority-medium",
            "bar_color": "#475569",
            "note": "",
        },
    )
    safe_prio = html.escape(result.predicted_priority.upper())
    top_prob = result.priority_probabilities.get(result.predicted_priority, 0.0)

    st.markdown(
        f"""
        <div class="stai-card {style['card_class']}">
            <div class="stai-card-label">Predicted Priority</div>
            <div class="stai-priority-row">
                <span class="stai-priority-badge {style['badge_class']}">
                    <span class="stai-priority-dot"></span>{safe_prio}
                </span>
                <span class="stai-prob-chip">Class probability: {top_prob:.1%}</span>
            </div>
            <p class="stai-card-meta">
                {html.escape(style['note'])}<br/>
                Model: <strong>Logistic Regression (C=1.0, balanced weights)</strong> &bull;
                Input vector: <code>{result.priority_feature_dim:,}</code> features.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Priority Class Probabilities Card (natively supported by LogisticRegression.predict_proba)
    ordered_classes = ["high", "medium", "low"]
    bars_html = []
    for cls in ordered_classes:
        if cls not in result.priority_probabilities:
            continue
        prob = result.priority_probabilities[cls]
        pct = max(0.0, min(100.0, prob * 100.0))
        color = PRIORITY_STYLES[cls]["bar_color"]
        bars_html.append(
            f'<div class="stai-prob-row">'
            f'<div class="stai-prob-header">'
            f'<span>{cls.title()}</span>'
            f'<span class="stai-prob-pct">{prob:.2%}</span>'
            f'</div>'
            f'<div class="stai-prob-track">'
            f'<div class="stai-prob-fill" style="width: {pct:.2f}%; background-color: {color};"></div>'
            f'</div>'
            f'</div>'
        )

    prob_card_html = (
        '<div class="stai-card">'
        '<div class="stai-prob-title">Priority Class Probabilities '
        '(<code>LogisticRegression.predict_proba</code>)</div>'
        f'{"".join(bars_html)}'
        '<p class="stai-prob-caption">'
        'Probabilities come directly from the saved balanced-weight Logistic Regression model '
        'and are not post-hoc calibrated.'
        '</p>'
        '</div>'
    )
    st.markdown(prob_card_html, unsafe_allow_html=True)

    # Technical Preprocessing & Feature Inspection Expander
    with st.expander("Inspect Preprocessing & Extracted Features", expanded=False):
        st.markdown(
            f"**Inference time:** `{result.inference_time_ms:.1f} ms` &nbsp;|&nbsp; "
            f"**Matched TF-IDF n-grams:** `{result.matched_tfidf_terms}`"
        )
        st.markdown("**Processed Text (input to fitted TF-IDF vectorizers):**")
        st.code(result.processed_text, language="text")

        st.markdown("**Extracted Numerical Features (exact Priority input order before StandardScaler):**")
        num_table = _render_html_table(
            headers=[("Feature", False), ("Value", True)],
            rows=[
                [(str(k), False, False), (str(v), True, False)]
                for k, v in result.numerical_features.items()
            ],
        )
        st.markdown(num_table, unsafe_allow_html=True)


def _render_model_info_and_metrics(predictor: SmartTicketPredictor) -> None:
    st.divider()
    st.markdown(
        '<div class="stai-section-title">Model Information &amp; Verified Evaluation Metrics</div>',
        unsafe_allow_html=True,
    )

    q_m = predictor.metrics["queue"]
    p_m = predictor.metrics["priority"]

    tab_metrics, tab_artifacts, tab_limits = st.tabs(
        ["Verified Metrics", "Artifacts & Pipeline", "Academic Scope & Limitations"]
    )

    with tab_metrics:
        metrics_table = _render_html_table(
            headers=[
                ("Target", False),
                ("Selected Model", False),
                ("Config", False),
                ("CV Macro F1 (3-fold)", True),
                ("Test Accuracy", True),
                ("Test Macro Precision", True),
                ("Test Macro Recall", True),
                ("Test Macro F1", True),
                ("Test Weighted F1", True),
            ],
            rows=[
                [
                    ("Queue (10 classes)", False, False),
                    (q_m.model_name, False, False),
                    (q_m.selected_config, False, False),
                    (f"{q_m.cv_macro_f1:.6f} (± {q_m.cv_macro_f1_std:.6f})", True, False),
                    (f"{q_m.test_accuracy:.6f}", True, False),
                    (f"{q_m.test_macro_precision:.6f}", True, False),
                    (f"{q_m.test_macro_recall:.6f}", True, False),
                    (f"{q_m.test_macro_f1:.6f}", True, False),
                    (f"{q_m.test_weighted_f1:.6f}", True, False),
                ],
                [
                    ("Priority (3 classes)", False, False),
                    (p_m.model_name, False, False),
                    (p_m.selected_config, False, False),
                    (f"{p_m.cv_macro_f1:.6f} (± {p_m.cv_macro_f1_std:.6f})", True, False),
                    (f"{p_m.test_accuracy:.6f}", True, False),
                    (f"{p_m.test_macro_precision:.6f}", True, False),
                    (f"{p_m.test_macro_recall:.6f}", True, False),
                    (f"{p_m.test_macro_f1:.6f}", True, False),
                    (f"{p_m.test_weighted_f1:.6f}", True, False),
                ],
            ],
        )
        st.markdown(metrics_table, unsafe_allow_html=True)
        st.caption(
            "Metrics are loaded directly from Models/Model_Comparison/cv_comparison.csv and "
            "Evaluation/test_comparison.csv (training set: 15,497 tickets; held-out test set: 3,873 tickets)."
        )

    with tab_artifacts:
        qa = predictor.queue_audit
        pa = predictor.priority_audit
        pass_badge = '<span class="stai-badge-pass">PASS</span>'
        art_table = _render_html_table(
            headers=[
                ("Target", False),
                ("Saved Artifact", False),
                ("Text Features", False),
                ("Numerical Scaler", False),
                ("Total Features", True),
                ("SHA-256", False),
            ],
            rows=[
                [
                    ("Queue", False, False),
                    (qa.relative_path, False, False),
                    (f"TF-IDF n-grams {qa.ngram_range}", False, False),
                    (qa.scaler_type, False, False),
                    (f"{qa.n_features:,}", True, False),
                    (pass_badge if qa.sha256_verified else "FAIL", False, qa.sha256_verified),
                ],
                [
                    ("Priority", False, False),
                    (pa.relative_path, False, False),
                    (f"TF-IDF n-grams {pa.ngram_range}", False, False),
                    (f"{pa.scaler_type} ({', '.join(pa.numeric_columns)})", False, False),
                    (f"{pa.n_features:,}", True, False),
                    (pass_badge if pa.sha256_verified else "FAIL", False, pa.sha256_verified),
                ],
            ],
        )
        st.markdown(art_table, unsafe_allow_html=True)
        st.markdown(
            """
            <div class="stai-card">
                <div class="stai-card-label">Exact Inference Pipeline (Transform-Only)</div>
                <ol style="margin: 0.35rem 0 0 1.2rem; padding: 0; color: #0F172A; font-size: 0.9rem; line-height: 1.6;">
                    <li><strong>Stage 3 text cleaning:</strong> case folding, <code>&lt;br&gt;</code> tag removal, URL/email stripping, escaped and literal whitespace normalization.</li>
                    <li><strong>Stage 4 spaCy processing:</strong> <code>en_core_web_sm</code> tokenization, lemmatization (with <code>data</code> lemma pinning and placeholder merging), and protected-term stopword filtering.</li>
                    <li><strong>Task 3 numerical features:</strong> <code>word_count</code>, <code>char_count</code>, <code>subject_length</code>, <code>body_length</code>, <code>has_subject</code>.</li>
                    <li><strong>Transform-only inference:</strong> reuses fitted TF-IDF vectorizers and Priority <code>StandardScaler</code> directly from each saved <code>.joblib</code> bundle.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_limits:
        st.markdown(
            """
            <div class="stai-card">
                <ul style="margin: 0 0 0 1.15rem; padding: 0; color: #0F172A; font-size: 0.9rem; line-height: 1.65;">
                    <li><strong>Academic demonstration system:</strong> Models were trained and evaluated on 19,370 English-filtered tickets (15,497 train / 3,873 test) as a university NLP project; this application is not intended for unattended production triage.</li>
                    <li><strong>Severe Queue class imbalance:</strong> Queue spans 10 departments with a <code>21.27:1</code> imbalance ratio, contributing to modest overall held-out test Macro F1 (<code>0.353764</code>) and lower recall on rare departments such as <em>Sales and Pre-Sales</em> and <em>General Inquiry</em>.</li>
                    <li><strong>English-only training scope:</strong> Both models were trained on English-filtered tickets; non-English inputs may yield sparse or zero TF-IDF vocabulary matches.</li>
                    <li><strong>Probability transparency:</strong> <code>LinearSVC</code> (Queue) does not output probabilities, so only the predicted department label is shown; <code>LogisticRegression</code> (Priority) outputs uncalibrated balanced-weight class probabilities.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================================
# 4. MAIN ENTRYPOINT
# ============================================================================

def main() -> None:
    st.set_page_config(
        page_title="SmartTicket AI",
        page_icon="🎫",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session_state()

    st.markdown(
        """
        <div class="stai-hero">
            <div class="stai-hero-top">
                <div>
                    <div class="stai-hero-title">SmartTicket AI</div>
                    <div class="stai-hero-subtitle">
                        Automated Support Ticket Department (Queue) &amp; Priority Classification
                    </div>
                </div>
                <span class="stai-hero-badge">Linear SVM + Logistic Regression</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        predictor = get_predictor()
    except Exception as exc:
        st.error(f"Failed to initialize SmartTicket AI models or preprocessing pipeline: {exc}")
        st.info(
            "Verify that you launched the app from the SmartTicket-NLP repository root "
            "using Python 3.13 with Application/requirements.txt installed."
        )
        st.stop()

    _render_sidebar(predictor)

    col_input, col_output = st.columns([1.05, 1.0], gap="large")

    with col_input:
        st.markdown('<div class="stai-section-title">Submit a Support Ticket</div>', unsafe_allow_html=True)
        st.text_input(
            "Ticket Subject (optional)",
            key="ticket_subject",
            placeholder="e.g., Unable to access billing portal after password reset",
            help="Optional (13.6% of training tickets had empty subjects; tracked via has_subject).",
            max_chars=500,
        )
        st.text_area(
            "Ticket Description (required)",
            key="ticket_description",
            height=220,
            placeholder="Describe the customer issue, error details, or support request in English...",
            help="Required. Enter at least a brief sentence describing the support issue.",
        )

        btn_col1, btn_col2 = st.columns(2, gap="small")
        with btn_col1:
            classify_clicked = st.button(
                "Classify Ticket",
                type="primary",
                width="stretch",
            )
        with btn_col2:
            st.button(
                "Clear Form",
                width="stretch",
                on_click=_clear_form,
            )

        if classify_clicked:
            with st.spinner("Preprocessing ticket text and running classification models..."):
                try:
                    prediction = predictor.predict(
                        subject=st.session_state["ticket_subject"],
                        description=st.session_state["ticket_description"],
                    )
                    st.session_state["last_result"] = prediction
                    st.session_state["last_error"] = None
                except ValueError as val_err:
                    st.session_state["last_result"] = None
                    st.session_state["last_error"] = str(val_err)
                except Exception as run_err:
                    st.session_state["last_result"] = None
                    st.session_state["last_error"] = f"Prediction error: {run_err}"

        if st.session_state["last_error"]:
            st.error(st.session_state["last_error"])

    with col_output:
        if st.session_state["last_result"] is not None:
            _render_prediction_results(st.session_state["last_result"])
        else:
            st.markdown('<div class="stai-section-title">Classification Results</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div class="stai-empty-state">
                    <div class="stai-empty-title">Ready to Classify</div>
                    <p class="stai-empty-text">
                        Enter a ticket subject and description on the left &mdash; or choose a sample
                        ticket from the sidebar &mdash; then click <strong>Classify Ticket</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    _render_model_info_and_metrics(predictor)


if __name__ == "__main__":
    main()
