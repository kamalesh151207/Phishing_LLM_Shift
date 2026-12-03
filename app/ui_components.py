"""Modular enterprise SaaS UI views and live corporate-palette charts for PhishGuard AI."""

from __future__ import annotations

import html
import json
import os
import pickle
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from phishing_detector.subtype_analysis import analyze_phishing_subtypes
from theme import PALETTE

SAMPLE_EMAILS: dict[str, dict[str, str]] = {
    "-- Custom Email Input --": {"subject": "", "sender": "", "body": ""},
    "Phishing Sample 1: Credential Verification Lure (Synthetic)": {
        "subject": "Action Required: Unusual Sign-In Detected on Account",
        "sender": "security-alert@mail-notice-example.invalid",
        "body": (
            "Dear [USER_NAME], our automated security monitor detected an unrecognized sign-in attempt "
            "on your online banking profile earlier today. To prevent temporary restriction of transfers "
            "and statement access, please confirm your identity and validate your credentials within 24 hours. "
            "Complete account verification immediately at hxxp://yourbank-secure-verify[.]com/login so your "
            "access is not suspended pending manual review."
        ),
    },
    "Phishing Sample 2: Delivery Hold / Redelivery Fee (Synthetic)": {
        "subject": "Delivery Hold Notice for Parcel [TRACKING_ID]",
        "sender": "dispatch@parcel-notice-example.invalid",
        "body": (
            "Hello recipient, your scheduled parcel shipment could not be delivered from the regional "
            "distribution warehouse due to an incomplete address confirmation. A small redelivery fee "
            "confirmation is required before the courier can schedule the next delivery window. "
            "Please confirm your delivery address within 48 hours at hxxp://parcelco-redeliver-hub[.]com/schedule "
            "to prevent return to sender."
        ),
    },
    "Phishing Sample 3: Hybrid IT Helpdesk + Payroll Lure (Synthetic)": {
        "subject": "Urgent Mailbox Quota & Direct Deposit Sync Required",
        "sender": "helpdesk@internal-sync-example.invalid",
        "body": (
            "Attention employee, your mailbox has exceeded 95% of its storage quota and your password sync "
            "token expires tonight. In addition, payroll operations require immediate confirmation of your "
            "direct deposit routing profile before Friday disbursement. Please sign in at "
            "hxxp://ithelpdesk-payroll-sync[.]com/reset to avoid account lock and payment delay."
        ),
    },
    "Ambiguous Sample 4: Generic Suspicious Notice (Subtype Unclear)": {
        "subject": "Important Notice Regarding Your Pending Record",
        "sender": "",
        "body": (
            "Dear customer, your account will be suspended unless you review the pending update immediately "
            "at hxxp://fake-bank[.]com before the end of the day."
        ),
    },
    "Legitimate Sample 5: Team Meeting Schedule Update (Synthetic)": {
        "subject": "Updated Time for Friday Project Coordination Meeting",
        "sender": "coordinator@campus-dept-example.invalid",
        "body": (
            "Hi team, the weekly project coordination meeting has been moved to 3:00 PM in Room 4 on Friday. "
            "Please bring your status notes on the dataset preprocessing checklist. No response is required "
            "unless you have a scheduling conflict."
        ),
    },
    "Legitimate Sample 6: Routine Monthly Statement Advisory (Synthetic)": {
        "subject": "Monthly Statement Summary Available in Portal",
        "sender": "statements@yourbank-info-example.invalid",
        "body": (
            "Hello [USER_NAME], your monthly account summary for the completed billing period has been prepared "
            "and archived inside your document vault. You may review itemized entries during your next normal "
            "sign-in. No immediate action is needed if recent entries match your records."
        ),
    },
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#E2E8F0",
    "axes.labelcolor": "#334155",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "text.color": "#172B4D",
})


def load_artifacts(repo_root: Path) -> dict[str, Any]:
    """Load real trained models, evaluation metrics, and pilot dataset."""
    models: dict[str, Any] = {}
    for key, label in [
        ("logreg", "TF-IDF + Logistic Regression"),
        ("svm", "TF-IDF + Calibrated Linear SVM"),
    ]:
        p = repo_root / f"models/{key}.pkl"
        if p.exists():
            with p.open("rb") as fh:
                models[key] = {"name": label, "pipeline": pickle.load(fh), "path": p}

    metrics: dict[str, Any] = {}
    metrics_path = repo_root / "reports/metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    master_df: pd.DataFrame | None = None
    master_path = repo_root / "data/processed/master.csv"
    if master_path.exists():
        try:
            master_df = pd.read_csv(master_path)
        except Exception:
            master_df = None

    return {"models": models, "metrics": metrics, "master_df": master_df}


def shield_svg(size: int = 26) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path d="M12 2L4 5.5V11.5C4 16.8 7.4 21.6 12 23C16.6 21.6 20 16.8 20 11.5V5.5L12 2Z" '
        'fill="#EFF6FF" stroke="#2563EB" stroke-width="1.8"/>'
        '<path d="M9 12L11 14L15 9.5" stroke="#2563EB" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


def render_top_bar(page_title: str, description: str) -> None:
    """Render the slim corporate top bar."""
    st.markdown(
        f"""
        <div class="pg-topbar">
            <div class="pg-topbar-left">
                {shield_svg(28)}
                <div>
                    <h1 class="pg-topbar-title">{html.escape(page_title)}</h1>
                    <p class="pg-topbar-sub">{html.escape(description)}</p>
                </div>
            </div>
            <div class="pg-proto-tag">Academic Research Prototype &bull; Phase I</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        """
        <div class="pg-disclaimer">
            <strong>Research Prototype Notice:</strong> This application is an academic cybersecurity research
            prototype. Predictions are model-based assessments and should not be treated as definitive proof of
            malicious intent. The current Phase I evaluation does not establish production-grade security performance.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Dashboard Overview
# ---------------------------------------------------------------------------

def render_dashboard_page(
    model_key: str,
    model_label: str,
    metrics: dict[str, Any],
    master_df: pd.DataFrame | None,
    threshold: float,
) -> None:
    render_top_bar(
        "PhishGuard AI",
        "Intelligent Phishing Detection and Email Security Analysis",
    )

    m = metrics.get(model_key, {}) if metrics else {}
    n_total = f"{len(master_df):,}" if master_df is not None else "Unavailable"
    n_test = f"{int(m['n_test'])}" if "n_test" in m else "Unavailable"
    f1_val = f"{m['f1']:.3f}" if "f1" in m else "Unavailable"
    auc_val = f"{m['auc']:.3f}" if "auc" in m else "Unavailable"
    fpr_val = f"{m['fpr_at_95_recall']:.3f}" if "fpr_at_95_recall" in m else "Unavailable"

    st.markdown(
        f"""
        <div class="pg-metric-grid">
            <div class="pg-metric-card">
                <div class="pg-metric-top"><span class="pg-metric-label">Active Classifier</span><span>&#9881;</span></div>
                <div class="pg-metric-val" style="font-size:16px;">{html.escape(model_label)}</div>
                <div class="pg-metric-sub">Word 1–2 TF-IDF &bull; Cutoff {threshold:.2f}</div>
            </div>
            <div class="pg-metric-card">
                <div class="pg-metric-top"><span class="pg-metric-label">Pilot Dataset</span><span>&#128194;</span></div>
                <div class="pg-metric-val">{html.escape(n_total)} emails</div>
                <div class="pg-metric-sub">Human + Scripted-Template Pilot</div>
            </div>
            <div class="pg-metric-card">
                <div class="pg-metric-top"><span class="pg-metric-label">Held-Out Test Set</span><span>&#9989;</span></div>
                <div class="pg-metric-val">{html.escape(n_test)} emails</div>
                <div class="pg-metric-sub">Stratified 20% Evaluation Split</div>
            </div>
            <div class="pg-metric-card">
                <div class="pg-metric-top"><span class="pg-metric-label">Pilot F1 / ROC-AUC</span><span>&#128200;</span></div>
                <div class="pg-metric-val">{html.escape(f1_val)} / {html.escape(auc_val)}</div>
                <div class="pg-metric-sub">Verified from reports/metrics.json</div>
            </div>
            <div class="pg-metric-card">
                <div class="pg-metric-top"><span class="pg-metric-label">FPR @ 95% Recall</span><span>&#128737;</span></div>
                <div class="pg-metric-val">{html.escape(fpr_val)}</div>
                <div class="pg-metric-sub">Primary Operational Metric</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.markdown(
            """
            <div class="pg-card">
                <p class="pg-card-title">Phase I Capabilities &amp; Operational Focus</p>
                <p class="pg-card-desc">
                    Extending Gutierrez et al. (2026) from human-vs-LLM phishing attribution to the operational
                    phishing-versus-legitimate filtering task.
                </p>
                <ul style="margin:0 0 8px 18px; line-height:1.65;">
                    <li><strong>Binary ML Detector:</strong> Classifies emails as PHISHING or LEGITIMATE using
                    verified TF-IDF linear baselines (Logistic Regression and Calibrated Linear SVM).</li>
                    <li><strong>Independent Subtype Analysis:</strong> Rule-based pattern analyzer surfaces likely
                    phishing categories and observed indicators without altering model probability.</li>
                    <li><strong>False-Positive Emphasis:</strong> Evaluates FPR at 95% recall to protect legitimate
                    correspondence from erroneous blocking.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Email Analysis Workspace", type="primary"):
            st.session_state["pg_nav"] = "Email Analysis"
            st.rerun()

    with col_right:
        st.markdown(
            """
            <div class="pg-card">
                <p class="pg-card-title">Phase I vs. Planned Phase II Scope</p>
                <p class="pg-card-desc">Transparent separation of completed pilot work and future research.</p>
                <p style="margin:0 0 6px 0;"><strong>Completed in Phase I:</strong></p>
                <ul style="margin:0 0 10px 18px; line-height:1.55;">
                    <li>1,200-email pilot corpus (Nazario, SpamAssassin, fallback templates)</li>
                    <li>TF-IDF + Logistic Regression &amp; Calibrated SVM</li>
                    <li>PhishGuard AI interactive dashboard &amp; Phase I report</li>
                </ul>
                <p style="margin:0 0 6px 0;"><strong>Planned for Phase II:</strong></p>
                <ul style="margin:0; line-height:1.55;">
                    <li>Local Ollama LLMs (Llama 3.1, Mistral, Qwen)</li>
                    <li>Quantile length matching (80–250 tokens) &amp; LOGO shift</li>
                    <li>Paraphrase attacks, DistilBERT, and hybrid fusion</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 2: Email Analysis Workspace
# ---------------------------------------------------------------------------

def render_email_analysis_page(
    model_key: str,
    model_label: str,
    pipeline: Any,
    threshold: float,
) -> None:
    render_top_bar(
        "Email Analysis",
        "Inspect suspicious email content, review classification scores, and examine indicator evidence.",
    )

    st.markdown('<div class="pg-card">', unsafe_allow_html=True)
    st.markdown(
        '<p class="pg-card-title">Email Inspection Workspace</p>'
        '<p class="pg-card-desc">Enter or load a fictional email below. Analysis runs locally against the active '
        f'<strong>{html.escape(model_label)}</strong> pipeline at decision threshold <strong>{threshold:.2f}</strong>.</p>',
        unsafe_allow_html=True,
    )

    def _on_sample_change() -> None:
        choice = st.session_state["pg_sample_choice"]
        sample = SAMPLE_EMAILS.get(choice, SAMPLE_EMAILS["-- Custom Email Input --"])
        st.session_state["pg_subject"] = sample["subject"]
        st.session_state["pg_sender"] = sample["sender"]
        st.session_state["pg_body"] = sample["body"]
        st.session_state["pg_submitted"] = False

    def _on_clear() -> None:
        st.session_state["pg_subject"] = ""
        st.session_state["pg_sender"] = ""
        st.session_state["pg_body"] = ""
        st.session_state["pg_sample_choice"] = "-- Custom Email Input --"
        st.session_state["pg_submitted"] = False

    st.selectbox(
        "Load a fictional demonstration email (optional)",
        options=list(SAMPLE_EMAILS.keys()),
        key="pg_sample_choice",
        on_change=_on_sample_change,
    )

    c_subj, c_send = st.columns([1.45, 1.0])
    with c_subj:
        subject = st.text_input(
            "Email Subject",
            key="pg_subject",
            placeholder="e.g., Action Required: Monthly Account Verification Notice",
        )
    with c_send:
        sender = st.text_input(
            "Sender Address (optional)",
            key="pg_sender",
            placeholder="e.g., notice@example-domain.invalid",
        )

    body = st.text_area(
        "Email Body",
        key="pg_body",
        height=220,
        placeholder="Paste email body content here (use fictional placeholders; do not enter real credentials)...",
    )

    b1, b2, _sp = st.columns([1.15, 0.95, 3.8])
    analyze_clicked = b1.button("Analyze Email", type="primary", width="stretch")
    b2.button("Clear Input", type="secondary", on_click=_on_clear, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    if analyze_clicked:
        if not body.strip() and not subject.strip():
            st.session_state["pg_submitted"] = False
            st.warning("Please enter an email subject or body before running analysis.")
        elif len(f"{subject} {body}".split()) < 3:
            st.session_state["pg_submitted"] = False
            st.warning("Input is too short for reliable classification. Please enter a fuller message.")
        else:
            st.session_state["pg_submitted"] = True

    if st.session_state.get("pg_submitted"):
        if not body.strip() and not subject.strip():
            st.warning("Please enter an email subject or body before running analysis.")
        else:
            with st.spinner("Evaluating binary classifier, pattern indicators, and lexical weights..."):
                _render_analysis_results(
                    model_key=model_key,
                    pipeline=pipeline,
                    subject=subject,
                    body=body,
                    sender=sender,
                    threshold=threshold,
                )


def _render_analysis_results(
    model_key: str,
    pipeline: Any,
    subject: str,
    body: str,
    sender: str,
    threshold: float,
) -> None:
    combined_text = f"Subject: {subject.strip()}\n\n{body.strip()}" if subject.strip() else body.strip()
    try:
        prob_phish = float(pipeline.predict_proba([combined_text])[0, 1])
    except Exception as exc:
        st.error(f"Classification error handled safely: {exc}")
        return

    is_phishing = prob_phish >= threshold
    confidence = prob_phish if is_phishing else (1.0 - prob_phish)
    near_boundary = abs(prob_phish - threshold) < 0.12

    if is_phishing and not near_boundary:
        card_cls, pill_cls = "pg-status-phish", "pg-pill-phish"
        status_label = "PHISHING DETECTED"
        summary = "Model phishing probability exceeds the configured binary decision threshold."
    elif is_phishing and near_boundary:
        card_cls, pill_cls = "pg-status-warn", "pg-pill-warn"
        status_label = "PHISHING DETECTED (UNCERTAIN MARGIN)"
        summary = f"Probability ({prob_phish:.1%}) is close to the threshold ({threshold:.2f}). Analyst review is advised."
    elif not is_phishing and near_boundary:
        card_cls, pill_cls = "pg-status-warn", "pg-pill-warn"
        status_label = "LEGITIMATE (BORDERLINE / UNCERTAIN)"
        summary = f"Scored below the threshold ({threshold:.2f}), though probability ({prob_phish:.1%}) lies near the boundary."
    else:
        card_cls, pill_cls = "pg-status-legit", "pg-pill-legit"
        status_label = "LEGITIMATE"
        summary = "Model phishing probability is cleanly below the configured decision threshold."

    st.markdown(
        f"""
        <div class="pg-result-card {card_cls}">
            <div class="pg-status-pill {pill_cls}">{status_label}</div>
            <p style="margin:0; font-size:14px; color:#334155;">{html.escape(summary)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Classification", "PHISHING" if is_phishing else "LEGITIMATE")
    c2.metric("Phishing Probability", f"{prob_phish:.1%}")
    c3.metric("Classification Confidence", f"{confidence:.1%}")
    c4.metric("Threshold Used", f"{threshold:.2f}")

    # Separate Phishing-Type Identification (only if PHISHING)
    if is_phishing:
        st.markdown(
            """
            <div class="pg-card" style="margin-top:14px;">
                <p class="pg-card-title">Phishing-Type Identification (Separate Rule-Based Analysis)</p>
                <p class="pg-card-desc">
                    This subtype assessment uses independent lexical indicator rules rather than a trained
                    subtype ML classifier. Match labels reflect observed indicator strength, not ML probabilities.
                </p>
            """,
            unsafe_allow_html=True,
        )
        res = analyze_phishing_subtypes(subject=subject, body=body, sender=sender)
        detected = res["detected_types"]
        obs = res["general_observations"]

        if detected:
            for item in detected:
                pill_color = "#DC2626" if "Strong" in item.match_strength else ("#D97706" if "Moderate" in item.match_strength else "#2563EB")
                pill_bg = "#FEF2F2" if "Strong" in item.match_strength else ("#FFFBEB" if "Moderate" in item.match_strength else "#EFF6FF")
                bullets = "".join(f"<li>{html.escape(ind)}</li>" for ind in item.observed_indicators)
                st.markdown(
                    f"""
                    <div class="pg-subtype-item">
                        <div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px;">
                            <strong style="color:#172B4D; font-size:15px;">{html.escape(item.subtype)}</strong>
                            <span style="background:{pill_bg}; color:{pill_color}; border:1px solid {pill_color}33;
                                  border-radius:5px; padding:2px 8px; font-size:12px; font-weight:600;">
                                {html.escape(item.match_strength)}
                            </span>
                        </div>
                        <div style="margin-top:8px; font-size:13.5px; color:#334155;">
                            <strong>Observed Indicators:</strong>
                            <ul style="margin:4px 0 6px 18px;">{bullets}</ul>
                            <strong>Interpretation (Inferred Intent):</strong> {html.escape(item.inferred_intent)}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.warning(str(res["fallback_message"]))
            if res.get("weak_candidates"):
                with st.expander("Weak partial cues observed (insufficient for reliable subtype assignment)"):
                    for wc in res["weak_candidates"]:
                        st.write(f"- **{wc.subtype}** ({wc.match_strength}): {', '.join(wc.observed_indicators)}")

        if obs:
            st.caption("Observed message context: " + " | ".join(obs))
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="pg-notice"><strong>No Phishing Subtype Assigned:</strong> The binary classifier '
            "predicted LEGITIMATE, so phishing-type categorization is not displayed.</div>",
            unsafe_allow_html=True,
        )

    # Feature Attribution Section
    st.markdown('<div class="pg-card">', unsafe_allow_html=True)
    st.markdown(
        '<p class="pg-card-title">Model Feature Attribution</p>'
        '<p class="pg-card-desc">Top TF-IDF n-gram weights contributing to the binary model score. '
        "These statistical weights reflect training-corpus patterns and are not definitive proof of sender intent.</p>",
        unsafe_allow_html=True,
    )
    _render_feature_attribution(model_key=model_key, pipeline=pipeline, combined_text=combined_text)
    st.markdown("</div>", unsafe_allow_html=True)


def _render_feature_attribution(model_key: str, pipeline: Any, combined_text: str) -> None:
    tfidf = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("clf")
    if tfidf is None or clf is None or not hasattr(clf, "coef_"):
        st.info(
            f"The selected model (`{model_key}`) uses calibrated SVM folds (`CalibratedClassifierCV`) "
            "and does not expose a single linear token coefficient vector. Switch to **TF-IDF + Logistic Regression** "
            "in Settings to inspect lexical feature weights."
        )
        return

    vec = tfidf.transform([combined_text])
    nz = vec.nonzero()[1]
    if len(nz) == 0:
        st.info("No tokens in this email matched the trained TF-IDF vocabulary (`min_df=2`).")
        return

    names = tfidf.get_feature_names_out()
    coefs = clf.coef_[0]
    contribs = [(str(names[i]), float(vec[0, i]), float(coefs[i] * vec[0, i])) for i in nz]
    contribs.sort(key=lambda item: abs(item[2]), reverse=True)
    top = contribs[:12]

    df_attr = pd.DataFrame(
        [
            {
                "Feature (n-gram)": term,
                "Direction": "Towards PHISHING" if val > 0 else "Towards LEGITIMATE",
                "Contribution": round(val, 4),
            }
            for term, _tf, val in top
        ]
    )

    c_chart, c_tbl = st.columns([1.15, 1.0])
    with c_chart:
        plot_items = list(reversed(top[:10]))
        terms = [x[0] for x in plot_items]
        vals = [x[2] for x in plot_items]
        bar_cols = [PALETTE["danger"] if v > 0 else PALETTE["success"] for v in vals]

        fig, ax = plt.subplots(figsize=(5.3, 3.5))
        ax.barh(terms, vals, color=bar_cols, edgecolor="#E2E8F0", linewidth=0.5, alpha=0.90)
        ax.axvline(0.0, color="#64748B", linewidth=1.0)
        ax.set_xlabel("Relative Contribution (- Legitimate | + Phishing)", fontsize=8.8)
        ax.set_title("Top Contributing Lexical Features", fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="both", labelsize=8.5)
        ax.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with c_tbl:
        st.dataframe(df_attr, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 3: Analytics (Corporate-Blue Live Matplotlib Charts from Real Data)
# ---------------------------------------------------------------------------

def render_analytics_page(
    repo_root: Path,
    models: dict[str, Any],
    metrics: dict[str, Any],
    master_df: pd.DataFrame | None,
) -> None:
    render_top_bar(
        "Evaluation Analytics",
        "Pilot dataset statistics, model comparison metrics, ROC/PR diagnostics, and Phase II roadmap.",
    )

    st.markdown(
        '<div class="pg-notice"><strong>Pilot Scope Notice:</strong> Metrics and curves below reflect '
        "actual Phase I pilot runs (960 training / 240 held-out test emails from Nazario, SpamAssassin, and "
        "scripted fallback templates). Cross-generator shift, paraphrase attacks, and DistilBERT are planned for Phase II.</div>",
        unsafe_allow_html=True,
    )

    # Metrics Table Card
    st.markdown('<div class="pg-card"><p class="pg-card-title">Phase I Pilot Evaluation Summary</p>', unsafe_allow_html=True)
    if metrics:
        rows = [
            {
                "Model": "TF-IDF + Logistic Regression" if k == "logreg" else "TF-IDF + Calibrated Linear SVM",
                "F1 Score": round(float(v["f1"]), 3),
                "ROC-AUC": round(float(v["auc"]), 3),
                "FPR @ 0.50": round(float(v.get("fpr_at_default", 0.0)), 3),
                "FPR @ 95% Recall": round(float(v["fpr_at_95_recall"]), 3),
                "Recall Achieved": round(float(v["recall_at_95_fpr"]), 3),
                "Test Size": int(v["n_test"]),
            }
            for k, v in metrics.items()
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.warning("Evaluation metrics (`reports/metrics.json`) unavailable.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Row 1: Dataset Composition + Model Comparison
    c1, c2 = st.columns(2)
    with c1:
        if master_df is not None:
            st.markdown('<div class="pg-card"><p class="pg-card-title">Pilot Corpus Composition</p>', unsafe_allow_html=True)
            counts = master_df.groupby(["author_type", "label"]).size().unstack(fill_value=0)
            fig, ax = plt.subplots(figsize=(5.4, 3.5))
            x = np.arange(2)
            w = 0.34
            legit = [int(counts.loc["human", "legitimate"]), int(counts.loc["llm", "legitimate"])]
            phish = [int(counts.loc["human", "phishing"]), int(counts.loc["llm", "phishing"])]
            b1 = ax.bar(x - w / 2, legit, w, label="Legitimate", color="#60A5FA")
            b2 = ax.bar(x + w / 2, phish, w, label="Phishing", color="#2563EB")
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", fontsize=9, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(["Human Corpora", "Template Fallback"])
            ax.set_ylabel("Email Count")
            ax.set_ylim(0, 480)
            ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption("Total = 1,200 emails (400 human legit, 400 human phish, 200 template legit, 200 template phish).")
            st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        if metrics:
            st.markdown('<div class="pg-card"><p class="pg-card-title">Model Performance Comparison</p>', unsafe_allow_html=True)
            lr, svm = metrics["logreg"], metrics["svm"]
            fig, ax = plt.subplots(figsize=(5.4, 3.5))
            labels = ["F1 Score", "ROC-AUC", "Recall Achieved"]
            x = np.arange(len(labels))
            w = 0.32
            b1 = ax.bar(x - w / 2, [lr["f1"], lr["auc"], lr["recall_at_95_fpr"]], w, label="Logistic Regression", color="#60A5FA")
            b2 = ax.bar(x + w / 2, [svm["f1"], svm["auc"], svm["recall_at_95_fpr"]], w, label="Calibrated Linear SVM", color="#2563EB")
            for bars in (b1, b2):
                for bar in bars:
                    v = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(0.85, 1.06)
            ax.set_ylabel("Score")
            ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption("Held-out stratified test set (n = 240). Models differ by one test sample.")
            st.markdown("</div>", unsafe_allow_html=True)

    # Row 2: Live ROC + Precision-Recall + Confusion Matrices from real models & master.csv
    if master_df is not None and "logreg" in models and "svm" in models:
        X = master_df["text"].fillna("").astype(str).tolist()
        y = (master_df["label"].astype(str) == "phishing").astype(int).to_numpy()
        _xtr, X_te, _ytr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        p_lr = models["logreg"]["pipeline"].predict_proba(X_te)[:, 1]
        p_svm = models["svm"]["pipeline"].predict_proba(X_te)[:, 1]

        c3, c4 = st.columns(2)
        with c3:
            st.markdown('<div class="pg-card"><p class="pg-card-title">ROC Curves (Held-Out Test Set)</p>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5.4, 3.5))
            fpr_l, tpr_l, _ = roc_curve(y_te, p_lr)
            fpr_s, tpr_s, _ = roc_curve(y_te, p_svm)
            ax.plot(fpr_l, tpr_l, color="#2563EB", linewidth=2.2, label="Logistic Regression (AUC = 1.000)")
            ax.plot(fpr_s, tpr_s, color="#15803D", linestyle="--", linewidth=2.0, label="Calibrated SVM (AUC = 1.000)")
            ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.2, label="Random Baseline")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.grid(True, color="#E2E8F0", linestyle="--", linewidth=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.markdown("</div>", unsafe_allow_html=True)

        with c4:
            st.markdown('<div class="pg-card"><p class="pg-card-title">Precision–Recall Curves</p>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5.4, 3.5))
            pr_l, rc_l, _ = precision_recall_curve(y_te, p_lr)
            pr_s, rc_s, _ = precision_recall_curve(y_te, p_svm)
            ax.plot(rc_l, pr_l, color="#2563EB", linewidth=2.2, label="Logistic Regression")
            ax.plot(rc_s, pr_s, color="#15803D", linestyle="--", linewidth=2.0, label="Calibrated SVM")
            ax.axvline(0.95, color="#DC2626", linestyle=":", linewidth=1.4, label="95% Recall Target")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_ylim(0.45, 1.03)
            ax.grid(True, color="#E2E8F0", linestyle="--", linewidth=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.markdown("</div>", unsafe_allow_html=True)

        # Confusion matrices side by side
        c5, c6 = st.columns(2)
        for col_box, m_name, probs in [
            (c5, "Confusion Matrix — Logistic Regression (n = 240)", p_lr),
            (c6, "Confusion Matrix — Calibrated Linear SVM (n = 240)", p_svm),
        ]:
            with col_box:
                st.markdown(f'<div class="pg-card"><p class="pg-card-title">{m_name}</p>', unsafe_allow_html=True)
                cm = confusion_matrix(y_te, (probs >= 0.5).astype(int), labels=[0, 1])
                fig, ax = plt.subplots(figsize=(4.8, 3.4))
                ax.imshow(cm, cmap="Blues", vmin=0, vmax=125)
                for i in range(2):
                    for j in range(2):
                        v = int(cm[i, j])
                        ax.text(j, i, f"{v}\n({100*v/240:.1f}%)", ha="center", va="center",
                                color="#FFFFFF" if v > 60 else "#172B4D", fontsize=11, fontweight="bold")
                ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
                ax.set_xticklabels(["Legitimate", "Phishing"])
                ax.set_yticklabels(["Legitimate", "Phishing"])
                ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
                plt.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)
                st.markdown("</div>", unsafe_allow_html=True)

    # Architecture & Phase II Timeline
    fig_dir = repo_root / "reports/figures"
    if (fig_dir / "fig_architecture.png").exists():
        st.markdown('<div class="pg-card"><p class="pg-card-title">System Architecture &amp; Planned Phase II Roadmap</p>', unsafe_allow_html=True)
        st.image(str(fig_dir / "fig_architecture.png"), caption="Implemented Phase I Pipeline vs. Planned Phase II Extensions", width="stretch")
        if (fig_dir / "fig_phase2_timeline.png").exists():
            st.image(str(fig_dir / "fig_phase2_timeline.png"), caption="Planned Phase II Four-Month Schedule (Future Work)", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 4: Model Information
# ---------------------------------------------------------------------------

def render_model_info_page(models: dict[str, Any], metrics: dict[str, Any]) -> None:
    render_top_bar(
        "Model Information",
        "Architecture, training data boundaries, subtype separation, and Phase II development roadmap.",
    )

    st.markdown(
        """
        <div class="pg-card">
            <p class="pg-card-title">Active Binary Classification Pipelines</p>
            <p class="pg-card-desc">Trained via scripts/05b_train_real.py on 960 stratified training emails (random_state=42).</p>
            <ul style="margin:0 0 8px 18px; line-height:1.65;">
                <li><strong>TF-IDF + Logistic Regression (<code>models/logreg.pkl</code>):</strong> Word 1–2-grams
                (<code>min_df=2</code>, max 20,000 features) paired with L2-regularized Logistic Regression
                (<code>C=1.0</code>, <code>class_weight='balanced'</code>). Supports direct per-token lexical attribution.</li>
                <li><strong>TF-IDF + Calibrated Linear SVM (<code>models/svm.pkl</code>):</strong> Identical TF-IDF
                vectorizer paired with <code>LinearSVC</code> wrapped in 3-fold sigmoid <code>CalibratedClassifierCV</code>.</li>
            </ul>
        </div>
        <div class="pg-card">
            <p class="pg-card-title">Separate Rule-Based Phishing-Type Analyzer</p>
            <p class="pg-card-desc">Implemented in <code>src/phishing_detector/subtype_analysis.py</code>.</p>
            <p style="margin:0; line-height:1.6;">
                Because neither the pilot corpus nor the binary classifiers contain verified multi-class phishing
                subtype labels across human and synthetic emails, subtype identification runs strictly as a separate
                rule-based pattern matcher after a PHISHING verdict. It never alters binary ML probabilities and
                displays indicator-match strength rather than synthetic confidence scores.
            </p>
        </div>
        <div class="pg-card">
            <p class="pg-card-title">Known Phase I Limitations &amp; Phase II Extensions</p>
            <ul style="margin:0; line-height:1.65; padding-left:18px;">
                <li><strong>Pilot Corpus Bias:</strong> High in-distribution AUC (1.000) reflects historical contrast
                between Nazario and SpamAssassin plus repeated scripted-template phrasing in the 400 fallback rows.</li>
                <li><strong>Length Discrepancy:</strong> Human emails span 80–399 tokens while fallback templates span
                77–85 tokens; Phase II enforces quantile matching within 80–250 tokens.</li>
                <li><strong>Planned Phase II Work:</strong> Local Ollama generation (Llama 3.1, Mistral, Qwen),
                leave-one-generator-out transfer, threshold recalibration, LLM paraphrase evasion, DistilBERT, and hybrid fusion.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 5: Settings
# ---------------------------------------------------------------------------

def render_settings_page(models: dict[str, Any]) -> None:
    render_top_bar(
        "Settings",
        "Configure the active binary classifier and operating decision threshold.",
    )

    st.markdown('<div class="pg-card">', unsafe_allow_html=True)
    st.markdown(
        '<p class="pg-card-title">Classifier &amp; Threshold Configuration</p>'
        '<p class="pg-card-desc">Settings apply immediately across the Dashboard and Email Analysis pages '
        "for this browser session.</p>",
        unsafe_allow_html=True,
    )

    keys = list(models.keys())
    cur_idx = keys.index(st.session_state["pg_model_key"]) if st.session_state["pg_model_key"] in keys else 0

    def _on_model_change() -> None:
        st.session_state["pg_model_key"] = st.session_state["pg_model_select"]

    def _on_thr_change() -> None:
        st.session_state["pg_threshold"] = float(st.session_state["pg_thr_slider"])

    def _on_reset_thr() -> None:
        st.session_state["pg_threshold"] = 0.50
        st.session_state["pg_thr_slider"] = 0.50

    st.selectbox(
        "Active Binary Classifier",
        options=keys,
        index=cur_idx,
        key="pg_model_select",
        on_change=_on_model_change,
        format_func=lambda k: models[k]["name"],
    )

    if "pg_thr_slider" not in st.session_state:
        st.session_state["pg_thr_slider"] = float(st.session_state["pg_threshold"])

    new_thr = st.slider(
        "Binary Decision Threshold (P(phishing))",
        min_value=0.10,
        max_value=0.95,
        step=0.01,
        key="pg_thr_slider",
        on_change=_on_thr_change,
    )

    st.button("Reset Threshold to Default (0.50)", type="secondary", on_click=_on_reset_thr)

    st.markdown(
        f"""
        <div class="pg-notice" style="margin-top:14px;">
            <strong>How Threshold Selection Works:</strong> Emails with predicted phishing probability
            &ge; <strong>{new_thr:.2f}</strong> are classified as PHISHING. Raising the threshold reduces false
            positives on legitimate mail; lowering it increases sensitivity. This setting affects only the binary
            decision—not the independent rule-based phishing-type analyzer.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
