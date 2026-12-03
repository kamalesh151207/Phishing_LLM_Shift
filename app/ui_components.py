"""Modular SaaS views and interactive Altair charts for PhishGuard AI."""

from __future__ import annotations

import html
import json
import pickle
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from icons import lucide_svg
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


def _altair_style(chart: alt.Chart) -> alt.Chart:
    """Apply clean white background, subtle gridlines, and Inter font to Altair charts."""
    return (
        chart.configure(background="#FFFFFF")
        .configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure_axis(
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=12,
            labelColor="#64748B",
            titleColor="#14243B",
            gridColor="#E5EAF1",
            domainColor="#E5EAF1",
        )
        .configure_legend(
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=11,
            labelColor="#334155",
            titleColor="#14243B",
            orient="top",
        )
        .configure_title(
            font="Inter, sans-serif",
            fontSize=14,
            fontWeight=600,
            color="#14243B",
            anchor="start",
        )
    )


def load_artifacts(repo_root: Path) -> dict[str, Any]:
    """Load real trained models, evaluation metrics, YAML configs, and pilot dataset."""
    models: dict[str, Any] = {}
    for key, label, short_name in [
        ("logreg", "TF-IDF + Logistic Regression", "Logistic Regression"),
        ("svm", "TF-IDF + Calibrated Linear SVM", "Calibrated Linear SVM"),
    ]:
        p = repo_root / f"models/{key}.pkl"
        if p.exists():
            with p.open("rb") as fh:
                models[key] = {
                    "name": label,
                    "short_name": short_name,
                    "pipeline": pickle.load(fh),
                    "path": p,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                }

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

    model_cfg: dict[str, Any] = {}
    cfg_path = repo_root / "configs/models.yaml"
    if cfg_path.exists():
        try:
            model_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            model_cfg = {}

    return {
        "models": models,
        "metrics": metrics,
        "master_df": master_df,
        "model_cfg": model_cfg,
    }


def render_top_header(
    breadcrumb: str,
    title: str,
    subtitle: str,
    model_short: str,
    threshold: float,
    show_settings_shortcut: bool = True,
) -> None:
    """Render compact enterprise top header with breadcrumb, status pills, and settings shortcut."""
    col_hdr, col_btn = st.columns([5.2, 1.1])
    with col_hdr:
        st.markdown(
            f"""
            <div class="pg-shell-header">
                <div>
                    <div class="pg-breadcrumb">PhishGuard AI &nbsp;/&nbsp; {html.escape(breadcrumb)}</div>
                    <h1 class="pg-page-title">{html.escape(title)}</h1>
                    <p class="pg-page-sub">{html.escape(subtitle)}</p>
                </div>
                <div class="pg-header-pills">
                    <span class="pg-status-chip">
                        <span class="pg-dot-green"></span>
                        {html.escape(model_short)} &bull; Thr {threshold:.2f}
                    </span>
                    <span class="pg-phase-pill">Phase I Research Prototype</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_btn:
        if show_settings_shortcut:
            st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
            if st.button("Settings", key=f"top_settings_{breadcrumb}", type="secondary", width="stretch"):
                st.session_state["pg_nav"] = "Settings"
                st.rerun()


def render_disclaimer() -> None:
    st.markdown(
        f"""
        <div class="pg-disclaimer">
            <div style="display:flex; align-items:flex-start; gap:8px;">
                {lucide_svg("info", color="#64748B", size=16)}
                <div>
                    <strong>Academic Research Notice:</strong> PhishGuard AI is an academic cybersecurity research
                    prototype. Model outputs and rule-based indicators are investigative assessments and should not be
                    treated as definitive proof of malicious intent or production-grade security assurance.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Dashboard — Security Overview
# ---------------------------------------------------------------------------

def render_dashboard_page(
    model_key: str,
    model_info: dict[str, Any],
    metrics: dict[str, Any],
    master_df: pd.DataFrame | None,
    threshold: float,
) -> None:
    render_top_header(
        breadcrumb="Dashboard",
        title="Security Overview",
        subtitle="Monitor phishing detection performance, model evaluation and email security research insights.",
        model_short=model_info["short_name"],
        threshold=threshold,
    )

    m = metrics.get(model_key, {}) if metrics else {}
    n_total = f"{len(master_df):,}" if master_df is not None else "Unavailable"
    n_phish = int((master_df["label"] == "phishing").sum()) if master_df is not None else 0
    n_legit = int((master_df["label"] == "legitimate").sum()) if master_df is not None else 0
    n_test = f"{int(m['n_test'])}" if "n_test" in m else "Unavailable"
    n_train = int(m["n_train"]) if "n_train" in m else 0
    f1_auc = f"{m['f1']:.3f} / {m['auc']:.3f}" if "f1" in m and "auc" in m else "Unavailable"
    fpr_95 = f"{m['fpr_at_95_recall']:.3f}" if "fpr_at_95_recall" in m else "Unavailable"

    st.markdown(
        f"""
        <div class="pg-kpi-grid">
            <div class="pg-kpi">
                <div class="pg-kpi-top">
                    <span class="pg-kpi-label">Pilot Dataset Size</span>
                    <span class="pg-kpi-icon">{lucide_svg("database", color="#2563EB", size=16)}</span>
                </div>
                <div class="pg-kpi-val">{html.escape(n_total)}</div>
                <div class="pg-kpi-desc">{n_phish:,} phishing &bull; {n_legit:,} legitimate</div>
            </div>
            <div class="pg-kpi">
                <div class="pg-kpi-top">
                    <span class="pg-kpi-label">Held-Out Test Set</span>
                    <span class="pg-kpi-icon">{lucide_svg("layers", color="#0891B2", size=16)}</span>
                </div>
                <div class="pg-kpi-val">{html.escape(n_test)}</div>
                <div class="pg-kpi-desc">{n_train:,} stratified training emails</div>
            </div>
            <div class="pg-kpi">
                <div class="pg-kpi-top">
                    <span class="pg-kpi-label">Active Classifier</span>
                    <span class="pg-kpi-icon">{lucide_svg("cpu", color="#2563EB", size=16)}</span>
                </div>
                <div class="pg-kpi-val" style="font-size:18px; line-height:1.35;">{html.escape(model_info["short_name"])}</div>
                <div class="pg-kpi-desc">Word 1–2 TF-IDF &bull; Cutoff {threshold:.2f}</div>
            </div>
            <div class="pg-kpi">
                <div class="pg-kpi-top">
                    <span class="pg-kpi-label">F1 Score / ROC-AUC</span>
                    <span class="pg-kpi-icon">{lucide_svg("activity", color="#16A34A", size=16)}</span>
                </div>
                <div class="pg-kpi-val">{html.escape(f1_auc)}</div>
                <div class="pg-kpi-desc">Verified in reports/metrics.json</div>
            </div>
            <div class="pg-kpi">
                <div class="pg-kpi-top">
                    <span class="pg-kpi-label">FPR at 95% Recall</span>
                    <span class="pg-kpi-icon">{lucide_svg("target", color="#16A34A", size=16)}</span>
                </div>
                <div class="pg-kpi-val">{html.escape(fpr_95)}</div>
                <div class="pg-kpi-desc">Primary false-positive metric</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick Actions Bar
    st.markdown('<div class="pg-card" style="padding:14px 18px;"><p class="pg-card-title" style="margin-bottom:10px;">Quick Actions</p>', unsafe_allow_html=True)
    qa1, qa2, qa3, qa4 = st.columns(4)
    if qa1.button("Analyze an Email", key="qa_analyze", type="primary", width="stretch"):
        st.session_state["pg_nav"] = "Email Analysis"
        st.rerun()
    if qa2.button("View Analytics", key="qa_analytics", type="secondary", width="stretch"):
        st.session_state["pg_nav"] = "Analytics"
        st.session_state["pg_analytics_focus"] = "All Analytics"
        st.rerun()
    if qa3.button("Compare Models", key="qa_compare", type="secondary", width="stretch"):
        st.session_state["pg_nav"] = "Analytics"
        st.session_state["pg_analytics_focus"] = "Confusion & FPR"
        st.rerun()
    if qa4.button("View Model Architecture", key="qa_arch", type="secondary", width="stretch"):
        st.session_state["pg_nav"] = "Model Information"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # Charts Row 1: Dataset Composition + Model Performance Comparison
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(
            f'<div class="pg-card"><div class="pg-card-head"><p class="pg-card-title">{lucide_svg("database", size=16)} Email Dataset Composition</p></div>'
            '<p class="pg-card-sub">Actual record counts from data/processed/master.csv across human and template sources.</p>',
            unsafe_allow_html=True,
        )
        if master_df is not None:
            comp = (
                master_df.groupby(["author_type", "label"])
                .size()
                .reset_index(name="Emails")
            )
            comp["Source Group"] = comp["author_type"].map(
                {"human": "Human Corpora", "llm": "Template Fallback"}
            )
            comp["Class"] = comp["label"].str.capitalize()
            chart_comp = _altair_style(
                alt.Chart(comp)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=36)
                .encode(
                    x=alt.X("Source Group:N", title="Source Group", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Emails:Q", title="Email Count", scale=alt.Scale(domain=[0, 460])),
                    xOffset="Class:N",
                    color=alt.Color(
                        "Class:N",
                        scale=alt.Scale(domain=["Legitimate", "Phishing"], range=["#16A34A", "#2563EB"]),
                    ),
                    tooltip=["Source Group:N", "Class:N", "Emails:Q"],
                )
                .properties(height=250)
            )
            st.altair_chart(chart_comp, width="stretch")
        else:
            st.info("Dataset file `data/processed/master.csv` is not available.")
        st.markdown("</div>", unsafe_allow_html=True)

    with c_right:
        st.markdown(
            f'<div class="pg-card"><div class="pg-card-head"><p class="pg-card-title">{lucide_svg("analytics", size=16)} Model Performance Comparison</p></div>'
            '<p class="pg-card-sub">Pilot test-set (n = 240) F1 score, ROC-AUC, and False Positive Rate at 95% recall.</p>',
            unsafe_allow_html=True,
        )
        if metrics:
            perf_rows = []
            for k, name in [("logreg", "Logistic Regression"), ("svm", "Calibrated Linear SVM")]:
                if k in metrics:
                    v = metrics[k]
                    perf_rows.extend([
                        {"Model": name, "Metric": "F1 Score", "Value": round(float(v["f1"]), 3)},
                        {"Model": name, "Metric": "ROC-AUC", "Value": round(float(v["auc"]), 3)},
                        {"Model": name, "Metric": "FPR @ 95% Recall", "Value": round(float(v["fpr_at_95_recall"]), 3)},
                    ])
            perf_df = pd.DataFrame(perf_rows)
            chart_perf = _altair_style(
                alt.Chart(perf_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=26)
                .encode(
                    x=alt.X("Metric:N", title="Evaluation Metric", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Value:Q", title="Score / Rate", scale=alt.Scale(domain=[0, 1.08])),
                    xOffset="Model:N",
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(
                            domain=["Logistic Regression", "Calibrated Linear SVM"],
                            range=["#2563EB", "#16A34A"],
                        ),
                    ),
                    tooltip=["Model:N", "Metric:N", alt.Tooltip("Value:Q", format=".3f")],
                )
                .properties(height=250)
            )
            st.altair_chart(chart_perf, width="stretch")
        else:
            st.info("Metrics file `reports/metrics.json` is not available.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 2: Performance Visualization (FPR vs Recall) + Research Progress
    c_bot1, c_bot2 = st.columns([1.05, 1.0])
    with c_bot1:
        st.markdown(
            f'<div class="pg-card"><div class="pg-card-head"><p class="pg-card-title">{lucide_svg("target", size=16)} Recall vs. False-Positive Safety</p></div>'
            '<p class="pg-card-sub">Comparison of achieved recall and false positive rate on 120 legitimate test emails.</p>',
            unsafe_allow_html=True,
        )
        if metrics:
            safety_rows = []
            for k, name in [("logreg", "Logistic Regression"), ("svm", "Calibrated Linear SVM")]:
                if k in metrics:
                    v = metrics[k]
                    safety_rows.extend([
                        {"Model": name, "Measure": "Recall Achieved", "Score": round(float(v["recall_at_95_fpr"]), 3)},
                        {"Model": name, "Measure": "FPR @ Default (0.50)", "Score": round(float(v.get("fpr_at_default", 0.0)), 3)},
                        {"Model": name, "Measure": "FPR @ 95% Recall", "Score": round(float(v["fpr_at_95_recall"]), 3)},
                    ])
            s_df = pd.DataFrame(safety_rows)
            chart_safety = _altair_style(
                alt.Chart(s_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=24)
                .encode(
                    x=alt.X("Measure:N", title="Operating Measure", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Score:Q", title="Rate", scale=alt.Scale(domain=[0, 1.08])),
                    xOffset="Model:N",
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(
                            domain=["Logistic Regression", "Calibrated Linear SVM"],
                            range=["#2563EB", "#0891B2"],
                        ),
                    ),
                    tooltip=["Model:N", "Measure:N", alt.Tooltip("Score:Q", format=".3f")],
                )
                .properties(height=230)
            )
            st.altair_chart(chart_safety, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with c_bot2:
        st.markdown(
            f"""
            <div class="pg-card">
                <div class="pg-card-head">
                    <p class="pg-card-title">{lucide_svg("check-circle", color="#16A34A", size=16)} Research Progress</p>
                </div>
                <p class="pg-card-sub">Clear separation between verified Phase I deliverables and planned Phase II work.</p>
                <div style="margin-bottom:12px;">
                    <span class="pg-badge pg-badge-legit">Completed — Phase I Pilot</span>
                    <ul style="margin:8px 0 0 18px; line-height:1.6; font-size:13.5px;">
                        <li>1,200-email pilot corpus (Nazario, SpamAssassin, fallback templates)</li>
                        <li>TF-IDF + Logistic Regression &amp; Calibrated Linear SVM baselines</li>
                        <li>Rule-based phishing subtype analyzer &amp; PhishGuard AI platform</li>
                    </ul>
                </div>
                <div style="border-top:1px solid #E5EAF1; padding-top:10px;">
                    <span class="pg-badge pg-badge-blue">Planned — Phase II Evaluation</span>
                    <ul style="margin:8px 0 0 18px; line-height:1.6; font-size:13.5px;">
                        <li>Local Ollama generation (Llama 3.1, Mistral 7B, Qwen 2.5)</li>
                        <li>Quantile length control (80–250 tokens) &amp; LOGO shift testing</li>
                        <li>Paraphrase attacks, DistilBERT fine-tuning &amp; hybrid fusion</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 2: Email Analysis — Investigation Workspace
# ---------------------------------------------------------------------------

def render_email_analysis_page(
    model_key: str,
    model_info: dict[str, Any],
    threshold: float,
) -> None:
    render_top_header(
        breadcrumb="Email Analysis",
        title="Email Threat Analysis",
        subtitle="Inspect suspicious messages and examine machine learning classification results and phishing indicators.",
        model_short=model_info["short_name"],
        threshold=threshold,
    )

    # Restore persisted input values if Streamlit cleaned up unmounted widget keys on page change
    for w_key, s_key, default_v in [
        ("pg_subject", "saved_subject", ""),
        ("pg_sender", "saved_sender", ""),
        ("pg_body", "saved_body", ""),
        ("pg_sample_choice", "saved_sample_choice", "-- Custom Email Input --"),
    ]:
        if w_key not in st.session_state:
            st.session_state[w_key] = st.session_state.get(s_key, default_v)

    def _on_sample_change() -> None:
        choice = st.session_state["pg_sample_choice"]
        sample = SAMPLE_EMAILS.get(choice, SAMPLE_EMAILS["-- Custom Email Input --"])
        st.session_state["pg_subject"] = sample["subject"]
        st.session_state["pg_sender"] = sample["sender"]
        st.session_state["pg_body"] = sample["body"]
        st.session_state["saved_sample_choice"] = choice
        st.session_state["saved_subject"] = sample["subject"]
        st.session_state["saved_sender"] = sample["sender"]
        st.session_state["saved_body"] = sample["body"]
        st.session_state["pg_submitted"] = False

    def _on_clear() -> None:
        st.session_state["pg_subject"] = ""
        st.session_state["pg_sender"] = ""
        st.session_state["pg_body"] = ""
        st.session_state["pg_sample_choice"] = "-- Custom Email Input --"
        st.session_state["saved_subject"] = ""
        st.session_state["saved_sender"] = ""
        st.session_state["saved_body"] = ""
        st.session_state["saved_sample_choice"] = "-- Custom Email Input --"
        st.session_state["pg_submitted"] = False

    col_left, col_right = st.columns([1.02, 1.0], gap="large")

    # LEFT PANEL — EMAIL INPUT
    with col_left:
        st.markdown('<div class="pg-card">', unsafe_allow_html=True)
        st.markdown(
            f'<p class="pg-card-title">{lucide_svg("mail-search", size=17)} Email Input</p>'
            '<p class="pg-card-desc">Load a fictional demonstration email or paste message details for local inspection.</p>',
            unsafe_allow_html=True,
        )

        st.selectbox(
            "Sample Email Selector",
            options=list(SAMPLE_EMAILS.keys()),
            key="pg_sample_choice",
            on_change=_on_sample_change,
        )

        subject = st.text_input(
            "Email Subject",
            key="pg_subject",
            placeholder="e.g., Action Required: Monthly Account Verification Notice",
        )
        sender = st.text_input(
            "Sender Address (optional)",
            key="pg_sender",
            placeholder="e.g., security-notice@example-domain.invalid",
            help="Provides domain context for rule-based indicators; binary ML scoring uses subject and body text.",
        )
        body = st.text_area(
            "Email Body",
            key="pg_body",
            height=260,
            placeholder=(
                "Paste the email body here for classification (use fictional placeholders; "
                "never submit real credentials or sensitive personal data)..."
            ),
        )

        b1, b2 = st.columns([1.2, 1.0])
        analyze_clicked = b1.button("Analyze Email", key="btn_analyze", type="primary", width="stretch")
        b2.button("Clear Input", key="btn_clear", type="secondary", on_click=_on_clear, width="stretch")
        st.session_state["saved_subject"] = subject
        st.session_state["saved_sender"] = sender
        st.session_state["saved_body"] = body
        st.session_state["saved_sample_choice"] = st.session_state.get("pg_sample_choice", "-- Custom Email Input --")
        st.markdown("</div>", unsafe_allow_html=True)

    # Validation & state update
    if analyze_clicked:
        if not body.strip() and not subject.strip():
            st.session_state["pg_submitted"] = False
            st.session_state["pg_input_error"] = "Please enter an email subject or body before running analysis."
        elif len(f"{subject} {body}".split()) < 3:
            st.session_state["pg_submitted"] = False
            st.session_state["pg_input_error"] = "Input is too short for reliable classification. Provide at least 3 words."
        else:
            st.session_state["pg_submitted"] = True
            st.session_state["pg_input_error"] = ""

    # RIGHT PANEL — ANALYSIS RESULTS
    with col_right:
        err_msg = st.session_state.get("pg_input_error", "")
        if err_msg:
            st.warning(err_msg)

        if not st.session_state.get("pg_submitted"):
            st.markdown(
                f"""
                <div class="pg-empty-state">
                    <div style="width:56px; height:56px; border-radius:14px; background:#EFF6FF;
                                border:1px solid #BFDBFE; display:flex; align-items:center; justify-content:center;
                                margin-bottom:14px;">
                        {lucide_svg("shield-check", color="#2563EB", size=28)}
                    </div>
                    <h3 style="margin:0 0 6px 0; color:#14243B; font-size:17px;">Ready for Email Inspection</h3>
                    <p style="margin:0; max-width:340px; font-size:13.5px; color:#64748B; line-height:1.55;">
                        Enter an email subject and body or choose a synthetic sample on the left, then click
                        <strong>Analyze Email</strong> to view ML classification, confidence, and rule-based indicators.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        if not body.strip() and not subject.strip():
            st.warning("Input is empty. Enter an email message and click Analyze Email.")
            return

        with st.spinner("Running ML classification, independent subtype rules, and feature attribution..."):
            _render_investigation_results(
                model_key=model_key,
                model_info=model_info,
                subject=subject,
                body=body,
                sender=sender,
                threshold=threshold,
            )


def _render_investigation_results(
    model_key: str,
    model_info: dict[str, Any],
    subject: str,
    body: str,
    sender: str,
    threshold: float,
) -> None:
    pipeline = model_info["pipeline"]
    combined = f"Subject: {subject.strip()}\n\n{body.strip()}" if subject.strip() else body.strip()

    try:
        prob_phish = float(pipeline.predict_proba([combined])[0, 1])
    except Exception as exc:
        st.error(f"Model inference error: {exc}")
        return

    is_phish = prob_phish >= threshold
    confidence = prob_phish if is_phish else (1.0 - prob_phish)
    near_boundary = abs(prob_phish - threshold) < 0.12

    # A. Classification Result
    if is_phish and not near_boundary:
        box_cls, badge_cls, icon_name = "pg-verdict-phish", "pg-badge-phish", "shield-alert"
        icon_col, verdict_label = "#DC2626", "PHISHING"
        desc = "Model probability exceeds the configured binary threshold."
    elif is_phish and near_boundary:
        box_cls, badge_cls, icon_name = "pg-verdict-warn", "pg-badge-warn", "alert-triangle"
        icon_col, verdict_label = "#D97706", "PHISHING (LOW MARGIN)"
        desc = f"Probability ({prob_phish:.1%}) is close to threshold ({threshold:.2f}). Manual review advised."
    elif not is_phish and near_boundary:
        box_cls, badge_cls, icon_name = "pg-verdict-warn", "pg-badge-warn", "alert-triangle"
        icon_col, verdict_label = "#D97706", "LEGITIMATE (BORDERLINE)"
        desc = f"Scored below threshold ({threshold:.2f}), but probability ({prob_phish:.1%}) lies near the boundary."
    else:
        box_cls, badge_cls, icon_name = "pg-verdict-legit", "pg-badge-legit", "shield-check"
        icon_col, verdict_label = "#16A34A", "LEGITIMATE"
        desc = "Model probability is cleanly below the binary phishing threshold."

    st.markdown(
        f"""
        <div class="pg-verdict-box {box_cls}">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;">
                <span class="pg-badge {badge_cls}">
                    {lucide_svg(icon_name, color=icon_col, size=15)} {verdict_label}
                </span>
                <span style="font-size:12px; color:#64748B;">
                    {html.escape(model_info["short_name"])} &bull; Threshold {threshold:.2f}
                </span>
            </div>
            <p style="margin:8px 0 0 0; font-size:13.5px; color:#334155;">{html.escape(desc)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # B. Model Confidence
    bar_color = "#DC2626" if is_phish else "#16A34A"
    if near_boundary:
        bar_color = "#D97706"
    pct_width = max(2, min(100, int(round(prob_phish * 100))))

    st.markdown(
        f"""
        <div class="pg-card" style="padding:14px 18px;">
            <div class="pg-card-head">
                <p class="pg-card-title" style="font-size:14.5px;">Model Confidence</p>
                <span style="font-size:13px; font-weight:600; color:#14243B;">P(phishing) = {prob_phish:.1%}</span>
            </div>
            <div class="pg-meter-track">
                <div style="width:{pct_width}%; height:100%; background:{bar_color}; border-radius:999px;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:12px; color:#64748B;">
                <span>Classification Confidence: <strong>{confidence:.1%}</strong></span>
                <span>Threshold Cutoff: <strong>{threshold:.2f}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    subtype_res = analyze_phishing_subtypes(subject=subject, body=body, sender=sender)
    general_obs = subtype_res["general_observations"]

    # C. Detected Indicators
    st.markdown('<div class="pg-card" style="padding:14px 18px;"><p class="pg-card-title" style="font-size:14.5px;">Detected Indicators</p>', unsafe_allow_html=True)
    if general_obs:
        for ob in general_obs:
            st.markdown(f"- {ob}")
    else:
        st.caption("No URL strings, urgent deadline phrases, or sender anomalies detected by surface checks.")
    st.markdown("</div>", unsafe_allow_html=True)

    # D. Phishing Subtype Analysis (ONLY shown if PHISHING)
    if is_phish:
        st.markdown(
            """
            <div class="pg-card" style="padding:14px 18px;">
                <p class="pg-card-title" style="font-size:14.5px;">Phishing Subtype Analysis (Independent Rule-Based)</p>
                <p class="pg-card-desc" style="margin-bottom:10px;">
                    Evaluated independently from ML probability. Match tags indicate pattern strength, not ML confidence.
                </p>
            """,
            unsafe_allow_html=True,
        )
        detected = subtype_res["detected_types"]
        if detected:
            for item in detected:
                pill_cls = (
                    "pg-badge-phish"
                    if "Strong" in item.match_strength
                    else ("pg-badge-warn" if "Moderate" in item.match_strength else "pg-badge-blue")
                )
                bullets = "".join(f"<li>{html.escape(ind)}</li>" for ind in item.observed_indicators)
                st.markdown(
                    f"""
                    <div class="pg-subtype-card">
                        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:6px;">
                            <strong style="color:#14243B; font-size:14px;">{html.escape(item.subtype)}</strong>
                            <span class="pg-badge {pill_cls}">{html.escape(item.match_strength)}</span>
                        </div>
                        <div style="margin-top:8px; font-size:13px; color:#334155;">
                            <strong>Observed Indicators:</strong>
                            <ul style="margin:4px 0 6px 18px;">{bullets}</ul>
                            <strong>Interpretation:</strong> {html.escape(item.inferred_intent)}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.warning(str(subtype_res["fallback_message"]))
            if subtype_res.get("weak_candidates"):
                with st.expander("Partial single-cue matches observed"):
                    for wc in subtype_res["weak_candidates"]:
                        st.write(f"- **{wc.subtype}** ({wc.match_strength}): {', '.join(wc.observed_indicators)}")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="pg-notice"><strong>Relevant Finding:</strong> Classified as LEGITIMATE; '
            "no phishing subtype is assigned. Lowering the threshold in Settings updates only the binary decision.</div>",
            unsafe_allow_html=True,
        )

    # E. Explanation and Evidence (Lexical Attribution)
    st.markdown(
        '<div class="pg-card" style="padding:14px 18px;"><p class="pg-card-title" style="font-size:14.5px;">Explanation &amp; Evidence (Model Feature Attribution)</p>'
        '<p class="pg-card-desc">Model-level TF-IDF lexical weights supporting this assessment. '
        "These statistical weights reflect pilot training correlations and are not definitive proof of intent.</p>",
        unsafe_allow_html=True,
    )
    _render_attribution_chart(model_key=model_key, pipeline=pipeline, combined_text=combined)
    st.markdown("</div>", unsafe_allow_html=True)


def _render_attribution_chart(model_key: str, pipeline: Any, combined_text: str) -> None:
    tfidf = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("clf")
    if tfidf is None or clf is None or not hasattr(clf, "coef_"):
        st.info(
            f"Active model (`{model_key}`) wraps calibrated SVM folds (`CalibratedClassifierCV`) without a single "
            "linear coefficient vector. Switch to **TF-IDF + Logistic Regression** in Settings to inspect token weights."
        )
        return

    vec = tfidf.transform([combined_text])
    nz = vec.nonzero()[1]
    if len(nz) == 0:
        st.info("No tokens matched the trained TF-IDF vocabulary (`min_df=2`).")
        return

    names = tfidf.get_feature_names_out()
    coefs = clf.coef_[0]
    contribs = [(str(names[i]), float(coefs[i] * vec[0, i])) for i in nz]
    contribs.sort(key=lambda item: abs(item[1]), reverse=True)
    top = contribs[:10]

    df_attr = pd.DataFrame(
        [
            {
                "Feature": term,
                "Contribution": round(val, 4),
                "Direction": "Towards Phishing" if val > 0 else "Towards Legitimate",
            }
            for term, val in top
        ]
    )

    chart = _altair_style(
        alt.Chart(df_attr)
        .mark_bar(cornerRadius=4, size=16)
        .encode(
            x=alt.X("Contribution:Q", title="Log-Odds Contribution (- Legitimate | + Phishing)"),
            y=alt.Y("Feature:N", sort=alt.EncodingSortField(field="Contribution", op="max", order="descending"), title=None),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(
                    domain=["Towards Phishing", "Towards Legitimate"],
                    range=["#DC2626", "#16A34A"],
                ),
            ),
            tooltip=["Feature:N", "Direction:N", alt.Tooltip("Contribution:Q", format="+.4f")],
        )
        .properties(height=235)
    )
    st.altair_chart(chart, width="stretch")
    with st.expander("View Feature Contribution Table"):
        st.dataframe(df_attr, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 3: Analytics — Research Intelligence
# ---------------------------------------------------------------------------

def render_analytics_page(
    repo_root: Path,
    models: dict[str, Any],
    metrics: dict[str, Any],
    master_df: pd.DataFrame | None,
) -> None:
    render_top_header(
        breadcrumb="Analytics",
        title="Research Intelligence",
        subtitle="Interactive evaluation curves, confusion matrices, threshold sweeps, and pilot corpus distributions.",
        model_short=models[st.session_state["pg_model_key"]]["short_name"],
        threshold=float(st.session_state["pg_threshold"]),
    )

    # Filter bar inside a clean white card
    st.markdown('<div class="pg-card" style="padding:14px 18px;">', unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1.2, 1.3, 1.3])
    model_filter = f1.selectbox(
        "Model Filter",
        options=["All Models", "Logistic Regression", "Calibrated Linear SVM"],
        key="analytics_model_filter",
    )
    focus_options = ["All Analytics", "ROC & Precision-Recall", "Confusion & FPR", "Dataset & Token Length"]
    default_focus = st.session_state.get("pg_analytics_focus", "All Analytics")
    focus_idx = focus_options.index(default_focus) if default_focus in focus_options else 0
    view_focus = f2.selectbox("Evaluation View", options=focus_options, index=focus_idx)
    st.session_state["pg_analytics_focus"] = view_focus
    eval_thr = f3.slider(
        "Interactive Threshold Preview",
        min_value=0.10,
        max_value=0.95,
        value=float(st.session_state["pg_threshold"]),
        step=0.05,
        key="analytics_thr_preview",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Downloads Card
    with st.expander("Export Reports & Evaluation Artifacts"):
        d1, d2, d3, d4 = st.columns(4)
        metrics_file = repo_root / "reports/metrics.json"
        if metrics_file.exists():
            d1.download_button(
                "Download metrics.json",
                data=metrics_file.read_bytes(),
                file_name="metrics.json",
                mime="application/json",
                width="stretch",
            )
        if master_df is not None:
            summary_csv = master_df.groupby(["label", "author_type", "generator"]).size().reset_index(name="count").to_csv(index=False)
            d2.download_button(
                "Dataset Summary CSV",
                data=summary_csv,
                file_name="pilot_dataset_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        roc_png = repo_root / "reports/figures/roc_logreg.png"
        if roc_png.exists():
            d3.download_button(
                "ROC Plot (PNG)",
                data=roc_png.read_bytes(),
                file_name="roc_logreg.png",
                mime="image/png",
                width="stretch",
            )
        pdf_rep = repo_root / "reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT_FINAL.pdf"
        if pdf_rep.exists():
            d4.download_button(
                "Phase I Report (PDF)",
                data=pdf_rep.read_bytes(),
                file_name="PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT_FINAL.pdf",
                mime="application/pdf",
                width="stretch",
            )

    if master_df is None or not models:
        st.info(
            "Local corpus (`data/processed/master.csv`) is excluded from version control to avoid "
            "redistributing raw email text. Displaying verified Phase I evaluation metrics and static "
            "diagnostic figures from `reports/metrics.json` and `reports/figures/`."
        )
        if metrics:
            st.markdown('<div class="pg-card"><p class="pg-card-title">Verified Phase I Pilot Metrics</p>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(metrics).T.reset_index(names="Model"), width="stretch", hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)
        fig_dir = repo_root / "reports/figures"
        for (l_fn, l_cap), (r_fn, r_cap) in [
            (("fig_dataset_composition.png", "Pilot Dataset Composition (n = 1,200)"), ("fig_model_comparison.png", "Pilot Model Performance Comparison")),
            (("confusion_logreg.png", "Confusion Matrix — Logistic Regression"), ("confusion_svm.png", "Confusion Matrix — Calibrated Linear SVM")),
            (("roc_logreg.png", "ROC Curve — Logistic Regression"), ("roc_svm.png", "ROC Curve — Calibrated Linear SVM")),
            (("pr_logreg.png", "Precision–Recall — Logistic Regression"), ("pr_svm.png", "Precision–Recall — Calibrated Linear SVM")),
        ]:
            c_a, c_b = st.columns(2)
            if (fig_dir / l_fn).exists():
                c_a.image(str(fig_dir / l_fn), caption=l_cap, width="stretch")
            if (fig_dir / r_fn).exists():
                c_b.image(str(fig_dir / r_fn), caption=r_cap, width="stretch")
        return

    # Compute real predictions on exact 80/20 stratified holdout (random_state=42)
    X = master_df["text"].fillna("").astype(str).tolist()
    y = (master_df["label"].astype(str) == "phishing").astype(int).to_numpy()
    _xtr, X_te, _ytr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    active_models: list[tuple[str, str, np.ndarray]] = []
    if model_filter in {"All Models", "Logistic Regression"} and "logreg" in models:
        active_models.append(("logreg", "Logistic Regression", models["logreg"]["pipeline"].predict_proba(X_te)[:, 1]))
    if model_filter in {"All Models", "Calibrated Linear SVM"} and "svm" in models:
        active_models.append(("svm", "Calibrated Linear SVM", models["svm"]["pipeline"].predict_proba(X_te)[:, 1]))

    # 1. Confusion & Threshold Sweep & Model Comparison
    if view_focus in {"All Analytics", "Confusion & FPR"}:
        cols_cm = st.columns(len(active_models))
        for col_box, (_k, name, probs) in zip(cols_cm, active_models):
            with col_box:
                y_pred = (probs >= eval_thr).astype(int)
                cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()
                fpr_val = fp / (fp + tn) if (fp + tn) else 0.0
                rec_val = tp / (tp + fn) if (tp + fn) else 0.0
                f1_val = f1_score(y_te, y_pred, zero_division=0)

                st.markdown(
                    f'<div class="pg-card"><p class="pg-card-title">Confusion Matrix — {name} (Thr {eval_thr:.2f})</p>'
                    f'<p class="pg-card-sub">F1 = {f1_val:.3f} &bull; Recall = {rec_val:.3f} &bull; FPR = {fpr_val:.3f} ({fp} FP / {tn + fp} Legitimate)</p>',
                    unsafe_allow_html=True,
                )
                cm_df = pd.DataFrame([
                    {"Actual": "Legitimate", "Predicted": "Legitimate", "Count": int(tn)},
                    {"Actual": "Legitimate", "Predicted": "Phishing", "Count": int(fp)},
                    {"Actual": "Phishing", "Predicted": "Legitimate", "Count": int(fn)},
                    {"Actual": "Phishing", "Predicted": "Phishing", "Count": int(tp)},
                ])
                base = alt.Chart(cm_df).encode(
                    x=alt.X("Predicted:N", title="Predicted Class", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Actual:N", title="Actual Class"),
                )
                rect = base.mark_rect(cornerRadius=4).encode(
                    color=alt.Color("Count:Q", scale=alt.Scale(range=["#EFF6FF", "#2563EB"]), legend=None),
                    tooltip=["Actual:N", "Predicted:N", "Count:Q"],
                )
                text = base.mark_text(fontSize=14, fontWeight="bold").encode(
                    text="Count:Q",
                    color=alt.condition(alt.datum.Count > 60, alt.value("#FFFFFF"), alt.value("#14243B")),
                )
                st.altair_chart(_altair_style((rect + text).properties(height=230)), width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)

        # Threshold sweep curve (FPR & Recall vs Threshold)
        st.markdown(
            '<div class="pg-card"><p class="pg-card-title">Threshold Sensitivity &amp; False-Positive Trade-Off</p>'
            '<p class="pg-card-sub">Computed directly from real held-out test probabilities (n = 240) across thresholds 0.05–0.95.</p>',
            unsafe_allow_html=True,
        )
        sweep_rows = []
        for _k, name, probs in active_models:
            for t in np.round(np.linspace(0.05, 0.95, 19), 2):
                yp = (probs >= t).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_te, yp, labels=[0, 1]).ravel()
                sweep_rows.append({"Model": name, "Threshold": float(t), "Metric": "Recall", "Rate": tp / (tp + fn)})
                sweep_rows.append({"Model": name, "Threshold": float(t), "Metric": "FPR", "Rate": fp / (fp + tn)})
        sw_df = pd.DataFrame(sweep_rows)
        chart_sw = _altair_style(
            alt.Chart(sw_df)
            .mark_line(point=True, strokeWidth=2.3)
            .encode(
                x=alt.X("Threshold:Q", title="Decision Threshold"),
                y=alt.Y("Rate:Q", title="Rate (0.0 – 1.0)", scale=alt.Scale(domain=[-0.03, 1.05])),
                color=alt.Color("Metric:N", scale=alt.Scale(domain=["Recall", "FPR"], range=["#2563EB", "#DC2626"])),
                strokeDash="Model:N",
                tooltip=["Model:N", "Metric:N", alt.Tooltip("Threshold:Q", format=".2f"), alt.Tooltip("Rate:Q", format=".3f")],
            )
            .properties(height=250)
        )
        st.altair_chart(chart_sw, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # 2. ROC & Precision-Recall Curves
    if view_focus in {"All Analytics", "ROC & Precision-Recall"}:
        c_roc, c_pr = st.columns(2)
        with c_roc:
            st.markdown('<div class="pg-card"><p class="pg-card-title">ROC Curve (Interactive)</p><p class="pg-card-sub">True Positive Rate vs. False Positive Rate on held-out test set.</p>', unsafe_allow_html=True)
            roc_rows = []
            for _k, name, probs in active_models:
                fpr_a, tpr_a, thr_a = roc_curve(y_te, probs)
                for f_v, t_v, th in zip(fpr_a, tpr_a, thr_a):
                    roc_rows.append({"Model": name, "FPR": float(f_v), "TPR": float(t_v), "Threshold": float(min(th, 1.0))})
            roc_df = pd.DataFrame(roc_rows)
            chart_roc = _altair_style(
                alt.Chart(roc_df)
                .mark_line(point=True, strokeWidth=2.4)
                .encode(
                    x=alt.X("FPR:Q", title="False Positive Rate", scale=alt.Scale(domain=[-0.02, 1.02])),
                    y=alt.Y("TPR:Q", title="True Positive Rate (Recall)", scale=alt.Scale(domain=[-0.02, 1.04])),
                    color=alt.Color("Model:N", scale=alt.Scale(domain=["Logistic Regression", "Calibrated Linear SVM"], range=["#2563EB", "#16A34A"])),
                    tooltip=["Model:N", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f"), alt.Tooltip("Threshold:Q", format=".3f")],
                )
                .properties(height=265)
            )
            st.altair_chart(chart_roc, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        with c_pr:
            st.markdown('<div class="pg-card"><p class="pg-card-title">Precision–Recall Curve (Interactive)</p><p class="pg-card-sub">Precision stability relative to the 95% recall target.</p>', unsafe_allow_html=True)
            pr_rows = []
            for _k, name, probs in active_models:
                p_a, r_a, _ = precision_recall_curve(y_te, probs)
                step = max(1, len(p_a) // 60)
                for pv, rv in zip(p_a[::step], r_a[::step]):
                    pr_rows.append({"Model": name, "Recall": float(rv), "Precision": float(pv)})
                pr_rows.append({"Model": name, "Recall": float(r_a[-1]), "Precision": float(p_a[-1])})
            pr_df = pd.DataFrame(pr_rows)
            line_pr = (
                alt.Chart(pr_df)
                .mark_line(strokeWidth=2.4)
                .encode(
                    x=alt.X("Recall:Q", title="Recall", scale=alt.Scale(domain=[0.0, 1.03])),
                    y=alt.Y("Precision:Q", title="Precision", scale=alt.Scale(domain=[0.45, 1.03])),
                    color=alt.Color("Model:N", scale=alt.Scale(domain=["Logistic Regression", "Calibrated Linear SVM"], range=["#2563EB", "#16A34A"])),
                    tooltip=["Model:N", alt.Tooltip("Recall:Q", format=".3f"), alt.Tooltip("Precision:Q", format=".3f")],
                )
            )
            rule_95 = alt.Chart(pd.DataFrame({"x": [0.95]})).mark_rule(color="#DC2626", strokeDash=[5, 4]).encode(x="x:Q")
            st.altair_chart(_altair_style((line_pr + rule_95).properties(height=265)), width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

    # 3. Dataset Distribution & Token Length Analysis
    if view_focus in {"All Analytics", "Dataset & Token Length"}:
        c_d1, c_d2 = st.columns(2)
        with c_d1:
            st.markdown('<div class="pg-card"><p class="pg-card-title">Dataset Source Breakdown</p><p class="pg-card-sub">Distribution across human corpora and scripted fallback templates.</p>', unsafe_allow_html=True)
            src_df = master_df.groupby(["source", "label"]).size().reset_index(name="Count")
            src_df["Label"] = src_df["label"].str.capitalize()
            chart_src = _altair_style(
                alt.Chart(src_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=34)
                .encode(
                    x=alt.X("source:N", title="Corpus Source", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Count:Q", title="Emails"),
                    color=alt.Color("Label:N", scale=alt.Scale(domain=["Legitimate", "Phishing"], range=["#16A34A", "#2563EB"])),
                    tooltip=["source:N", "Label:N", "Count:Q"],
                )
                .properties(height=250)
            )
            st.altair_chart(chart_src, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        with c_d2:
            st.markdown('<div class="pg-card"><p class="pg-card-title">Token-Length Distribution</p><p class="pg-card-sub">Whitespace token count histogram motivating Phase II quantile matching (80–250 tokens).</p>', unsafe_allow_html=True)
            len_df = master_df[["token_length", "author_type"]].copy()
            len_df["Source"] = len_df["author_type"].map({"human": "Human Corpora", "llm": "Template Fallback"})
            chart_len = _altair_style(
                alt.Chart(len_df)
                .mark_bar(opacity=0.82)
                .encode(
                    x=alt.X("token_length:Q", bin=alt.Bin(step=25), title="Whitespace Token Length"),
                    y=alt.Y("count():Q", title="Email Count"),
                    color=alt.Color("Source:N", scale=alt.Scale(domain=["Human Corpora", "Template Fallback"], range=["#2563EB", "#16A34A"])),
                    tooltip=["Source:N", "count():Q"],
                )
                .properties(height=250)
            )
            st.altair_chart(chart_len, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 4: Model Information
# ---------------------------------------------------------------------------

def render_model_info_page(
    models: dict[str, Any],
    metrics: dict[str, Any],
    model_cfg: dict[str, Any],
) -> None:
    render_top_header(
        breadcrumb="Model Information",
        title="Model Intelligence & Architecture",
        subtitle="Technical pipeline design, hyperparameter specifications, subtype separation, and Phase II scope.",
        model_short=models[st.session_state["pg_model_key"]]["short_name"],
        threshold=float(st.session_state["pg_threshold"]),
    )

    # Architectural Flow Diagram (Clean Light SVG)
    st.markdown(
        """
        <div class="pg-card">
            <p class="pg-card-title">Classification &amp; Independent Subtype Architecture</p>
            <p class="pg-card-desc">Binary ML scoring runs independently from rule-based phishing pattern analysis.</p>
            <div style="overflow-x:auto; padding:6px 0;">
                <svg viewBox="0 0 920 210" width="100%" xmlns="http://www.w3.org/2000/svg" style="min-width:680px;">
                    <defs>
                        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                            <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563EB"/>
                        </marker>
                        <marker id="arr_gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                            <path d="M 0 1 L 10 5 L 0 9 z" fill="#0891B2"/>
                        </marker>
                    </defs>
                    <!-- Primary ML Pipeline -->
                    <rect x="10" y="24" width="150" height="66" rx="10" fill="#FFFFFF" stroke="#E5EAF1" stroke-width="1.5"/>
                    <text x="85" y="52" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#14243B">Email Input</text>
                    <text x="85" y="70" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#64748B">Subject + Body</text>

                    <line x1="160" y1="57" x2="195" y2="57" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr)"/>

                    <rect x="198" y="24" width="155" height="66" rx="10" fill="#FFFFFF" stroke="#E5EAF1" stroke-width="1.5"/>
                    <text x="275" y="52" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#14243B">Text Preprocessing</text>
                    <text x="275" y="70" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#64748B">Clean &amp; Normalize</text>

                    <line x1="353" y1="57" x2="388" y2="57" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr)"/>

                    <rect x="391" y="24" width="160" height="66" rx="10" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.5"/>
                    <text x="471" y="52" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#14243B">TF-IDF Vectorization</text>
                    <text x="471" y="70" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#2563EB">Word 1–2-grams (20k)</text>

                    <line x1="551" y1="57" x2="586" y2="57" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr)"/>

                    <rect x="589" y="24" width="150" height="66" rx="10" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.5"/>
                    <text x="664" y="52" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#14243B">ML Classification</text>
                    <text x="664" y="70" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#2563EB">LR / Calibrated SVM</text>

                    <line x1="739" y1="57" x2="774" y2="57" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr)"/>

                    <rect x="777" y="24" width="133" height="66" rx="10" fill="#2563EB"/>
                    <text x="843" y="51" text-anchor="middle" font-family="Inter,sans-serif" font-size="12.5" font-weight="700" fill="#FFFFFF">Binary Verdict</text>
                    <text x="843" y="69" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#DBEAFE">Phishing / Legitimate</text>

                    <!-- Parallel Independent Subtype Branch -->
                    <path d="M 85 90 L 85 153 L 240 153" fill="none" stroke="#0891B2" stroke-width="1.7" stroke-dasharray="4 3" marker-end="url(#arr_gray)"/>
                    <rect x="244" y="120" width="275" height="66" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.4"/>
                    <text x="381" y="148" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#14243B">Independent Subtype Analysis</text>
                    <text x="381" y="166" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#64748B">Rule-based pattern matching (no ML probability mixing)</text>

                    <line x1="519" y1="153" x2="586" y2="153" stroke="#0891B2" stroke-width="1.7" stroke-dasharray="4 3" marker-end="url(#arr_gray)"/>

                    <rect x="590" y="120" width="320" height="66" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.4"/>
                    <text x="750" y="148" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#14243B">Phishing Pattern Indicators</text>
                    <text x="750" y="166" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#64748B">Observed evidence, match strength &amp; inferred intent</text>
                </svg>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        lr_cfg = model_cfg.get("baseline_lr", {})
        svm_cfg = model_cfg.get("baseline_svm", {})
        st.markdown(
            f"""
            <div class="pg-card">
                <div class="pg-card-head">
                    <p class="pg-card-title">{lucide_svg("check-circle", color="#16A34A", size=16)} Implemented Phase I Models</p>
                    <span class="pg-badge pg-badge-legit">Active</span>
                </div>
                <p class="pg-card-desc">Trained via scripts/05b_train_real.py on 960 stratified training emails.</p>
                <ul style="margin:0; padding-left:18px; line-height:1.65; font-size:13.5px;">
                    <li><strong>TF-IDF Vectorizer:</strong> Word 1–2-grams, <code>min_df=2</code>, max <code>20,000</code> features.</li>
                    <li><strong>Logistic Regression (<code>models/logreg.pkl</code>):</strong> <code>C={lr_cfg.get('C', 1.0)}</code>,
                    <code>max_iter={lr_cfg.get('max_iter', 1000)}</code>, <code>class_weight=balanced</code>. Exposes direct <code>coef_</code> weights.</li>
                    <li><strong>Calibrated Linear SVM (<code>models/svm.pkl</code>):</strong> <code>LinearSVC</code> wrapped with
                    <code>{svm_cfg.get('calibration_cv', 3)}-fold</code> sigmoid <code>CalibratedClassifierCV</code>.</li>
                    <li><strong>Evaluation Protocol:</strong> Primary metric FPR at 95% recall, plus FPR@0.50, F1, ROC-AUC, and PR curves on 240 held-out emails.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        bert_cfg = model_cfg.get("distilbert", {})
        hyb_cfg = model_cfg.get("hybrid_fusion", {})
        st.markdown(
            f"""
            <div class="pg-card">
                <div class="pg-card-head">
                    <p class="pg-card-title">{lucide_svg("layers", color="#2563EB", size=16)} Planned Phase II Extensions</p>
                    <span class="pg-badge pg-badge-blue">Planned — Not Executed</span>
                </div>
                <p class="pg-card-desc">Scaffolded in configs/models.yaml and scripts/06–11 for Phase II execution.</p>
                <ul style="margin:0; padding-left:18px; line-height:1.65; font-size:13.5px;">
                    <li><strong>Local Open-Weight LLMs:</strong> Llama 3.1 8B, Mistral 7B, and Qwen 2.5 7B via Ollama.</li>
                    <li><strong>Quantile Length Control &amp; Rich Features:</strong> 80–250 token matching + 13 style + 6 URL flags.</li>
                    <li><strong>DistilBERT (<code>{bert_cfg.get('pretrained_model', 'distilbert-base-uncased')}</code>):</strong>
                    Planned <code>epochs={bert_cfg.get('epochs', 3)}</code>, <code>max_length={bert_cfg.get('max_length', 256)}</code>, <code>lr={bert_cfg.get('learning_rate', 2e-5)}</code>.</li>
                    <li><strong>Hybrid Late Fusion:</strong> Meta-learner (<code>{hyb_cfg.get('meta_learner', 'logistic_regression')}</code>) combining tabular &amp; neural probabilities, plus LOGO shift &amp; paraphrase attack tests.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 5: Settings
# ---------------------------------------------------------------------------

def render_settings_page(
    models: dict[str, Any],
    model_cfg: dict[str, Any],
) -> None:
    render_top_header(
        breadcrumb="Settings",
        title="Platform Settings",
        subtitle="Configure active classifier selection, binary threshold, and inspect research configuration.",
        model_short=models[st.session_state["pg_model_key"]]["short_name"],
        threshold=float(st.session_state["pg_threshold"]),
        show_settings_shortcut=False,
    )

    keys = list(models.keys())
    cur_idx = keys.index(st.session_state["pg_model_key"]) if st.session_state["pg_model_key"] in keys else 0

    def _on_model_change() -> None:
        st.session_state["pg_model_key"] = st.session_state["pg_model_select"]
        st.session_state["pg_settings_saved"] = f"Active classifier switched to {models[st.session_state['pg_model_key']]['name']}."

    def _on_thr_change() -> None:
        st.session_state["pg_threshold"] = float(st.session_state["pg_thr_slider"])
        st.session_state["pg_settings_saved"] = f"Binary decision threshold updated to {st.session_state['pg_threshold']:.2f}."

    def _on_reset_thr() -> None:
        st.session_state["pg_threshold"] = 0.50
        st.session_state["pg_thr_slider"] = 0.50
        st.session_state["pg_settings_saved"] = "Binary decision threshold reset to default (0.50)."

    c_left, c_right = st.columns([1.15, 1.0], gap="large")
    with c_left:
        st.markdown('<div class="pg-card">', unsafe_allow_html=True)
        st.markdown(
            f'<p class="pg-card-title">{lucide_svg("settings", size=17)} Detection &amp; Threshold Controls</p>'
            '<p class="pg-card-desc">Changes apply immediately to Email Analysis and Dashboard KPIs.</p>',
            unsafe_allow_html=True,
        )
        st.selectbox(
            "Active Classification Model",
            options=keys,
            index=cur_idx,
            key="pg_model_select",
            on_change=_on_model_change,
            format_func=lambda k: models[k]["name"],
        )

        if "pg_thr_slider" not in st.session_state:
            st.session_state["pg_thr_slider"] = float(st.session_state["pg_threshold"])

        thr = st.slider(
            "Binary Classification Threshold (P(phishing))",
            min_value=0.10,
            max_value=0.95,
            step=0.01,
            key="pg_thr_slider",
            on_change=_on_thr_change,
        )

        st.button("Reset Threshold to Default (0.50)", key="btn_reset_thr", type="secondary", on_click=_on_reset_thr)

        if st.session_state.get("pg_settings_saved"):
            st.success(st.session_state["pg_settings_saved"])

        st.markdown(
            f"""
            <div class="pg-notice" style="margin-top:14px;">
                <strong>Threshold Effect:</strong> Messages with <code>P(phishing) &ge; {thr:.2f}</code> are
                labeled PHISHING. Increasing the threshold reduces false positives; lowering it increases sensitivity.
                Independent rule-based subtype rules remain unaffected.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with c_right:
        active_info = models[st.session_state["pg_model_key"]]
        seed_val = model_cfg.get("seed", 42)
        st.markdown(
            f"""
            <div class="pg-card">
                <p class="pg-card-title">{lucide_svg("cpu", size=17)} Model &amp; Research Configuration</p>
                <p class="pg-card-desc">Verified runtime parameters from workspace artifacts and configs/models.yaml.</p>
                <table style="width:100%; border-collapse:collapse; font-size:13.5px;">
                    <tr style="border-bottom:1px solid #E5EAF1;">
                        <td style="padding:8px 4px; color:#64748B;">Active Artifact</td>
                        <td style="padding:8px 4px; font-weight:600; color:#14243B; text-align:right;"><code>{html.escape(active_info['path'].name)}</code> ({active_info['size_kb']} KB)</td>
                    </tr>
                    <tr style="border-bottom:1px solid #E5EAF1;">
                        <td style="padding:8px 4px; color:#64748B;">Random Seed</td>
                        <td style="padding:8px 4px; font-weight:600; color:#14243B; text-align:right;">{seed_val}</td>
                    </tr>
                    <tr style="border-bottom:1px solid #E5EAF1;">
                        <td style="padding:8px 4px; color:#64748B;">Pilot Token Window</td>
                        <td style="padding:8px 4px; font-weight:600; color:#14243B; text-align:right;">80–400 whitespace tokens</td>
                    </tr>
                    <tr style="border-bottom:1px solid #E5EAF1;">
                        <td style="padding:8px 4px; color:#64748B;">Research Phase</td>
                        <td style="padding:8px 4px; font-weight:600; color:#2563EB; text-align:right;">Phase I Pilot</td>
                    </tr>
                    <tr>
                        <td style="padding:8px 4px; color:#64748B;">Application Version</td>
                        <td style="padding:8px 4px; font-weight:600; color:#14243B; text-align:right;">v1.2.0</td>
                    </tr>
                </table>
                <div style="margin-top:14px; padding-top:10px; border-top:1px solid #E5EAF1; font-size:12.5px; color:#64748B;">
                    <strong>Project:</strong> Robust Phishing Detection under LLM Generator Shift<br/>
                    <strong>Repository:</strong> https://github.com/kamalesh151207/Phishing_LLM_Shift
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
