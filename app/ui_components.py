"""Modular SaaS views, safe cross-platform model loading, and interactive Altair charts for PhishGuard AI."""

from __future__ import annotations

import html
import importlib
import json
import logging
import pickle
import platform
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

_MODEL_LOGGER = logging.getLogger("phishguard.models")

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

MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("logreg", "TF-IDF + Logistic Regression", "Logistic Regression"),
    ("svm", "TF-IDF + Calibrated Linear SVM", "Calibrated Linear SVM"),
)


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
            titleColor="#172B4D",
            gridColor="#E2E8F0",
            domainColor="#E2E8F0",
        )
        .configure_legend(
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=11,
            labelColor="#334155",
            titleColor="#172B4D",
            orient="top",
        )
        .configure_title(
            font="Inter, sans-serif",
            fontSize=14,
            fontWeight=600,
            color="#172B4D",
            anchor="start",
        )
    )


def _package_version(mod_name: str) -> str | None:
    try:
        mod = importlib.import_module(mod_name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def _extract_serialized_sklearn_version(pipeline: Any) -> str | None:
    """Inspect serialized _sklearn_version metadata recorded on the estimator or its steps."""
    try:
        state = pipeline.__getstate__()
        if isinstance(state, dict) and state.get("_sklearn_version"):
            return str(state["_sklearn_version"])
    except Exception:
        pass
    try:
        for est in getattr(pipeline, "named_steps", {}).values():
            st_dict = est.__getstate__()
            if isinstance(st_dict, dict) and st_dict.get("_sklearn_version"):
                return str(st_dict["_sklearn_version"])
    except Exception:
        pass
    return None


def _summarize_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """Deduplicate caught model-loading warnings while keeping useful version summaries."""
    if not caught:
        return []
    grouped: dict[str, int] = {}
    for w in caught:
        msg = f"{w.category.__name__}: {str(w.message).strip()}"
        grouped[msg] = grouped.get(msg, 0) + 1
    out: list[str] = []
    for msg, count in grouped.items():
        out.append(f"{msg} (x{count})" if count > 1 else msg)
    return out


def _validate_loaded_pipeline(key: str, pipeline: Any, installed_sklearn: str | None) -> tuple[bool, str | None, dict[str, Any]]:
    """Verify pipeline structure, TF-IDF preprocessing params, class labels, and finite predictions."""
    meta: dict[str, Any] = {
        "serialized_sklearn": _extract_serialized_sklearn_version(pipeline),
        "installed_sklearn": installed_sklearn or "unavailable",
        "steps": [],
        "classes": [],
        "vocab_size": 0,
        "ngram_range": None,
    }
    if not hasattr(pipeline, "predict_proba") or not hasattr(pipeline, "named_steps"):
        return False, "Artifact does not expose a scikit-learn Pipeline with `predict_proba`.", meta

    steps = getattr(pipeline, "named_steps", {})
    meta["steps"] = list(steps.keys())
    tfidf = steps.get("tfidf")
    clf = steps.get("clf")
    if tfidf is None or clf is None:
        return False, f"Pipeline missing expected `tfidf`/`clf` steps (found {meta['steps']}).", meta

    vocab = getattr(tfidf, "vocabulary_", None)
    if not vocab:
        return False, "TF-IDF vectorizer has no fitted `vocabulary_`.", meta
    meta["vocab_size"] = int(len(vocab))
    meta["ngram_range"] = tuple(getattr(tfidf, "ngram_range", ()))
    if meta["ngram_range"] != (1, 2) or getattr(tfidf, "min_df", None) != 2 or getattr(tfidf, "max_features", None) != 20000:
        return False, (
            f"Unexpected preprocessing configuration (ngram_range={meta['ngram_range']}, "
            f"min_df={getattr(tfidf, 'min_df', None)}, max_features={getattr(tfidf, 'max_features', None)})."
        ), meta

    if key == "logreg" and not hasattr(clf, "coef_"):
        return False, "Logistic Regression step missing fitted `coef_` weights.", meta
    if key == "svm" and not hasattr(clf, "calibrated_classifiers_"):
        return False, "Calibrated Linear SVM step missing fitted calibration folds.", meta

    classes = [int(c) for c in getattr(pipeline, "classes_", [])]
    meta["classes"] = classes
    if classes != [0, 1]:
        return False, f"Unexpected classification labels {classes}; expected `[0, 1]`.", meta

    try:
        probs = pipeline.predict_proba([
            "Monthly account summary statement is ready for viewing.",
            "Urgent action required: verify your password immediately at hxxp://verify[.]invalid.",
        ])
        probs_arr = np.asarray(probs, dtype=float)
        if probs_arr.shape != (2, 2) or not np.all(np.isfinite(probs_arr)):
            return False, f"Validation inference returned invalid shape/values ({probs_arr.shape}).", meta
        if np.any((probs_arr < 0.0) | (probs_arr > 1.0)):
            return False, "Validation inference returned probabilities outside [0, 1].", meta
    except Exception as exc:
        return False, f"Validation inference failed ({type(exc).__name__}: {exc}).", meta

    return True, None, meta


def _load_single_model(
    key: str,
    label: str,
    short_name: str,
    artifact_path: Path,
    installed_sklearn: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Safely unpickle, validate, and capture diagnostics for one trained model artifact."""
    status_rec: dict[str, Any] = {
        "key": key,
        "name": label,
        "short_name": short_name,
        "path": artifact_path,
        "exists": artifact_path.is_file(),
        "loaded": False,
        "health": "red",
        "status": "missing",
        "size_kb": None,
        "serialized_sklearn": None,
        "installed_sklearn": installed_sklearn or "unavailable",
        "classes": [],
        "vocab_size": 0,
        "warnings": [],
        "error": None,
    }

    if not artifact_path.exists():
        status_rec["error"] = f"Missing model artifact at {artifact_path}."
        _MODEL_LOGGER.warning("%s", status_rec["error"])
        return None, status_rec

    if not artifact_path.is_file():
        status_rec["status"] = "load_error"
        status_rec["error"] = f"Expected file at {artifact_path}, but found a non-file entry."
        _MODEL_LOGGER.error("%s", status_rec["error"])
        return None, status_rec

    try:
        size_bytes = artifact_path.stat().st_size
    except OSError as exc:
        status_rec["status"] = "load_error"
        status_rec["error"] = f"Unable to access {artifact_path}: {exc}"
        _MODEL_LOGGER.error("%s", status_rec["error"])
        return None, status_rec

    status_rec["size_kb"] = round(size_bytes / 1024.0, 1)
    if size_bytes == 0:
        status_rec["status"] = "corrupted"
        status_rec["error"] = f"Model file {artifact_path} is empty (0 bytes)."
        _MODEL_LOGGER.error("%s", status_rec["error"])
        return None, status_rec

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with artifact_path.open("rb") as fh:
                pipeline = pickle.load(fh)
    except ModuleNotFoundError as exc:
        mod_missing = getattr(exc, "name", str(exc))
        status_rec["status"] = "missing_dependency"
        status_rec["error"] = (
            f"Missing dependency or NumPy/scikit-learn module (`{mod_missing}`) while loading {artifact_path.name}. "
            "Install exact runtime dependencies via `pip install -r requirements.txt`."
        )
        _MODEL_LOGGER.error("%s", status_rec["error"])
        return None, status_rec
    except (pickle.UnpicklingError, EOFError) as exc:
        status_rec["status"] = "corrupted"
        status_rec["error"] = f"Corrupted or truncated pickle file {artifact_path.name} ({type(exc).__name__}: {exc})."
        _MODEL_LOGGER.error("%s", status_rec["error"])
        return None, status_rec
    except (ValueError, TypeError, AttributeError) as exc:
        status_rec["status"] = "incompatible_version"
        status_rec["error"] = (
            f"Incompatible model serialization version for {artifact_path.name} ({type(exc).__name__}: {exc}). "
            "Sync `scikit-learn==1.9.0` (`pip install -r requirements.txt`) or retrain with `scripts/05b_train_real.py --force`."
        )
        _MODEL_LOGGER.error("%s", status_rec["error"])
        return None, status_rec
    except OSError as exc:
        status_rec["status"] = "load_error"
        status_rec["error"] = f"Operating system error reading {artifact_path}: {exc}"
        _MODEL_LOGGER.error("%s", status_rec["error"])
        return None, status_rec
    except Exception as exc:
        status_rec["status"] = "load_error"
        status_rec["error"] = f"Unexpected error loading {artifact_path.name}: {type(exc).__name__}: {exc}"
        _MODEL_LOGGER.error("%s", status_rec["error"])
        return None, status_rec

    warning_msgs = _summarize_warnings(caught)
    is_valid, val_err, meta = _validate_loaded_pipeline(key, pipeline, installed_sklearn)
    status_rec["serialized_sklearn"] = meta["serialized_sklearn"]
    status_rec["classes"] = meta["classes"]
    status_rec["vocab_size"] = meta["vocab_size"]
    status_rec["warnings"] = warning_msgs

    if not is_valid:
        status_rec["status"] = "validation_failed"
        status_rec["error"] = val_err
        _MODEL_LOGGER.error("Validation failed for %s: %s", artifact_path.name, val_err)
        return None, status_rec

    version_mismatch = bool(
        meta["serialized_sklearn"]
        and installed_sklearn
        and meta["serialized_sklearn"] != installed_sklearn
    )
    if warning_msgs or version_mismatch:
        status_rec["health"] = "amber"
        status_rec["status"] = "compatibility_warning"
        for wm in warning_msgs:
            _MODEL_LOGGER.warning("%s: %s", artifact_path.name, wm)
    else:
        status_rec["health"] = "green"
        status_rec["status"] = "validated"

    status_rec["loaded"] = True
    return {
        "name": label,
        "short_name": short_name,
        "pipeline": pipeline,
        "path": artifact_path,
        "size_kb": status_rec["size_kb"],
        "serialized_sklearn": meta["serialized_sklearn"],
        "warnings": warning_msgs,
        "health": status_rec["health"],
    }, status_rec


def load_artifacts(repo_root: Path) -> dict[str, Any]:
    """Load trained models, evaluation metrics, corpus/summary, YAML configs, and cross-platform diagnostics."""
    resolved_root = Path(repo_root).resolve()
    models_dir = resolved_root / "models"
    train_script_path = resolved_root / "scripts" / "05b_train_real.py"
    master_path = resolved_root / "data" / "processed" / "master.csv"
    summary_path = resolved_root / "reports" / "pilot_dataset_summary.json"
    metrics_path = resolved_root / "reports" / "metrics.json"
    cfg_path = resolved_root / "configs" / "models.yaml"

    installed_sklearn = _package_version("sklearn")
    models: dict[str, Any] = {}
    model_statuses: list[dict[str, Any]] = []
    for key, label, short_name in MODEL_SPECS:
        artifact_path = models_dir / f"{key}.pkl"
        loaded_info, status_rec = _load_single_model(key, label, short_name, artifact_path, installed_sklearn)
        model_statuses.append(status_rec)
        if loaded_info is not None:
            models[key] = loaded_info

    missing_packages = [
        pkg for pkg in ("numpy", "pandas", "scipy", "sklearn", "yaml", "altair", "streamlit")
        if _package_version(pkg) is None
    ]

    metrics: dict[str, Any] = {}
    metrics_error: str | None = None
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            metrics = {}
            metrics_error = f"Could not parse {metrics_path.name}: {exc}"

    master_df: pd.DataFrame | None = None
    dataset_error: str | None = None
    if master_path.is_file():
        try:
            master_df = pd.read_csv(master_path)
        except Exception as exc:
            master_df = None
            dataset_error = f"Could not read {master_path}: {exc}"

    dataset_summary: dict[str, Any] | None = None
    if summary_path.is_file():
        try:
            dataset_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            dataset_summary = None

    model_cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            model_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            model_cfg = {}

    issues = [s for s in model_statuses if not s["loaded"]]
    warnings_list = list(dict.fromkeys(w for s in model_statuses for w in s["warnings"]))
    has_amber = any(s["health"] == "amber" for s in model_statuses)
    if issues:
        overall_health = "red"
    elif has_amber:
        overall_health = "amber"
    else:
        overall_health = "green"

    diagnostics: dict[str, Any] = {
        "repo_root": resolved_root,
        "models_dir": models_dir,
        "train_script_path": train_script_path,
        "train_script_exists": train_script_path.is_file(),
        "master_path": master_path,
        "master_exists": master_path.is_file(),
        "summary_path": summary_path,
        "summary_exists": summary_path.is_file(),
        "metrics_error": metrics_error,
        "dataset_error": dataset_error,
        "missing_packages": missing_packages,
        "model_statuses": model_statuses,
        "issues": issues,
        "warnings": warnings_list,
        "overall_health": overall_health,
        "runtime_info": {
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "scikit_learn": installed_sklearn or "unavailable",
            "numpy": _package_version("numpy") or "unavailable",
            "pandas": _package_version("pandas") or "unavailable",
            "streamlit": _package_version("streamlit") or "unavailable",
            "cwd": str(Path.cwd()),
        },
    }

    return {
        "models": models,
        "metrics": metrics,
        "master_df": master_df,
        "dataset_summary": dataset_summary,
        "model_cfg": model_cfg,
        "diagnostics": diagnostics,
    }


def active_model_label(model_info: dict[str, Any] | None) -> str:
    """Return display-safe active model short name."""
    if model_info is None:
        return "Model Unavailable"
    return str(model_info["short_name"])


def render_top_header(
    breadcrumb: str,
    title: str,
    subtitle: str,
    model_info: dict[str, Any] | None,
    threshold: float,
    show_settings_shortcut: bool = True,
) -> None:
    """Render unified SaaS top header with breadcrumb, status pills, and consistent settings control."""
    model_short = active_model_label(model_info)
    dot_cls = "pg-dot-green" if model_info is not None else "pg-dot-warn"

    with st.container(border=True, key=f"pg_card_hdr_{breadcrumb.lower().replace(' ', '_')}"):
        c_left, c_right = st.columns([3.7, 1.85], vertical_alignment="center")
        with c_left:
            st.markdown(
                f"""
                <div>
                    <div class="pg-breadcrumb">PhishGuard AI &nbsp;/&nbsp; {html.escape(breadcrumb)}</div>
                    <h1 class="pg-page-title">{html.escape(title)}</h1>
                    <p class="pg-page-sub">{html.escape(subtitle)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_right:
            st.markdown(
                f"""
                <div class="pg-header-pills">
                    <span class="pg-status-chip">
                        <span class="{dot_cls}"></span>
                        {html.escape(model_short)} &bull; Thr {threshold:.2f}
                    </span>
                    <span class="pg-phase-pill">Phase I Research Prototype</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if show_settings_shortcut:
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                _, btn_col = st.columns([1.0, 1.6])
                if btn_col.button(
                    "Platform Settings",
                    key=f"top_settings_{breadcrumb}",
                    type="secondary",
                    width="stretch",
                ):
                    st.session_state["pg_nav"] = "Settings"
                    st.rerun()


def _health_dot(health: str) -> str:
    if health == "green":
        return '<span class="pg-dot-green"></span>'
    if health == "amber":
        return '<span class="pg-dot-warn"></span>'
    return '<span class="pg-dot-err"></span>'


def render_model_health_card(
    diagnostics: dict[str, Any],
    models: dict[str, Any],
    always_show_card: bool = False,
) -> None:
    """Render compact Model Health status strip with collapsible Advanced Model Diagnostics."""
    overall_health = diagnostics.get("overall_health", "red")
    if not always_show_card and overall_health == "green":
        return

    statuses_by_key = {s["key"]: s for s in diagnostics.get("model_statuses", [])}
    lr_st = statuses_by_key.get("logreg", {"loaded": False, "health": "red"})
    svm_st = statuses_by_key.get("svm", {"loaded": False, "health": "red"})
    rt = diagnostics.get("runtime_info", {})
    installed_sk = str(rt.get("scikit_learn", "unavailable"))

    if overall_health == "green":
        badge_cls, badge_txt = "pg-badge-legit", "All Models Validated"
        compat_txt = "Compatible"
    elif overall_health == "amber":
        badge_cls, badge_txt = "pg-badge-warn", "Compatibility Warning"
        compat_txt = "Version Mismatch"
    else:
        badge_cls, badge_txt = "pg-badge-phish", "Action Required"
        compat_txt = "Unavailable" if not models else "Partial Availability"

    lr_text = "Available" if lr_st.get("loaded") else "Unavailable"
    svm_text = "Available" if svm_st.get("loaded") else "Unavailable"
    artifact_count = f"{len(models)} / {len(diagnostics.get('model_statuses', [])) or 2} Verified"

    serialized_versions = {
        str(s.get("serialized_sklearn"))
        for s in diagnostics.get("model_statuses", [])
        if s.get("serialized_sklearn")
    }
    if len(serialized_versions) == 1 and next(iter(serialized_versions)) != installed_sk:
        sk_label = f"{installed_sk} (saved {next(iter(serialized_versions))})"
    else:
        sk_label = installed_sk

    with st.container(border=True, key="pg_card_model_health"):
        st.markdown(
            f"""
            <div>
                <div class="pg-card-head">
                    <p class="pg-card-title">{lucide_svg("cpu", color="#2563EB", size=16)} Model Health</p>
                    <span class="pg-badge {badge_cls}">{badge_txt}</span>
                </div>
                <div class="pg-health-grid">
                    <div class="pg-health-item">
                        <span class="pg-health-label">Logistic Regression</span>
                        <span class="pg-health-val">{_health_dot(lr_st.get("health", "red"))} {lr_text}</span>
                    </div>
                    <div class="pg-health-item">
                        <span class="pg-health-label">Calibrated Linear SVM</span>
                        <span class="pg-health-val">{_health_dot(svm_st.get("health", "red"))} {svm_text}</span>
                    </div>
                    <div class="pg-health-item">
                        <span class="pg-health-label">Scikit-learn Version</span>
                        <span class="pg-health-val">{html.escape(sk_label)}</span>
                    </div>
                    <div class="pg-health-item">
                        <span class="pg-health-label">Model Artifact Status</span>
                        <span class="pg-health-val">{html.escape(artifact_count)}</span>
                    </div>
                    <div class="pg-health-item">
                        <span class="pg-health-label">Compatibility Status</span>
                        <span class="pg-health-val">{_health_dot(overall_health)} {html.escape(compat_txt)}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        issues = diagnostics.get("issues", [])
        warnings_list = diagnostics.get("warnings", [])
        if overall_health == "amber":
            st.warning(
                "One concise compatibility notice: serialized model metadata differs from installed "
                f"`scikit-learn {installed_sk}`. Expand **Advanced Model Diagnostics** for details."
            )
        elif issues:
            failed_names = ", ".join(s["short_name"] for s in issues)
            if len(models) == 0:
                st.error(
                    f"Unavailable classifiers: {failed_names}. Live email classification is disabled until valid "
                    "artifacts load. Expand **Advanced Model Diagnostics** for root cause and setup steps."
                )
            else:
                st.warning(
                    f"{failed_names} unavailable; remaining validated model stays active. Expand "
                    "**Advanced Model Diagnostics** for details."
                )

        with st.expander("Advanced Model Diagnostics", expanded=False):
            diag_rows = []
            for s in diagnostics.get("model_statuses", []):
                diag_rows.append({
                    "Model": s["name"],
                    "Health": str(s["health"]).upper(),
                    "Status": s["status"],
                    "Serialized sklearn": s.get("serialized_sklearn") or "—",
                    "Vocab": f"{s['vocab_size']:,}" if s.get("vocab_size") else "—",
                    "Classes": str(s.get("classes") or "—"),
                    "Size (KB)": f"{s['size_kb']:.1f}" if s["size_kb"] is not None else "—",
                    "Path": str(s["path"]),
                })
            st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)

            if issues:
                st.markdown("**Load / Validation Errors:**")
                for item in issues:
                    st.error(f"**{item['name']} (`models/{item['key']}.pkl`):** {item['error']}")

            if warnings_list:
                st.markdown("**Captured Serialization Warnings (Deduplicated):**")
                for w_msg in warnings_list:
                    st.caption(f"• {w_msg}")

            st.caption(
                f"Runtime: Python {rt.get('python')} on {rt.get('os')} | "
                f"scikit-learn {installed_sk} | numpy {rt.get('numpy')} | "
                f"Repo Root: {diagnostics.get('repo_root')}"
            )

            if issues or warnings_list:
                repo_root = diagnostics["repo_root"]
                st.markdown(
                    f"""
**Synchronize compatible environment or restore artifacts:**
```bash
git pull origin main
pip install --upgrade -r requirements.txt
```
- **Windows PowerShell (regenerate only if artifacts are missing/corrupted):**
```powershell
cd "{repo_root}"
pip install -r requirements-train.txt
python scripts\\05b_train_real.py
```
- **macOS Terminal:**
```bash
cd "{repo_root}"
pip install -r requirements-train.txt
python scripts/05b_train_real.py
```
                    """
                )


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


def _get_dataset_composition_df(
    master_df: pd.DataFrame | None,
    dataset_summary: dict[str, Any] | None,
) -> tuple[pd.DataFrame | None, str]:
    """Return actual dataset composition DataFrame from master.csv or verified summary JSON."""
    if master_df is not None and not master_df.empty:
        comp = (
            master_df.groupby(["author_type", "label"])
            .size()
            .reset_index(name="Emails")
        )
        comp["Source Group"] = comp["author_type"].map(
            {"human": "Human Corpora", "llm": "Template Fallback"}
        ).fillna(comp["author_type"].astype(str))
        comp["Class"] = comp["label"].str.capitalize()
        return comp, "live"

    if dataset_summary and dataset_summary.get("composition"):
        raw_comp = pd.DataFrame(dataset_summary["composition"])
        comp = raw_comp.groupby(["author_type", "label"], as_index=False)["emails"].sum()
        comp = comp.rename(columns={"emails": "Emails"})
        comp["Source Group"] = comp["author_type"].map(
            {"human": "Human Corpora", "llm": "Template Fallback"}
        ).fillna(comp["author_type"].astype(str))
        comp["Class"] = comp["label"].str.capitalize()
        return comp, "summary"

    return None, "missing"


def _kpi_card_html(label: str, icon_name: str, icon_color: str, value: str, desc: str, value_style: str = "") -> str:
    style_attr = f' style="{value_style}"' if value_style else ""
    return (
        '<div class="pg-kpi">'
        '<div class="pg-kpi-top">'
        f'<span class="pg-kpi-label">{html.escape(label)}</span>'
        f'<span class="pg-kpi-icon">{lucide_svg(icon_name, color=icon_color, size=15)}</span>'
        "</div>"
        f'<div class="pg-kpi-val"{style_attr}>{html.escape(value)}</div>'
        f'<div class="pg-kpi-desc">{html.escape(desc)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Page 1: Dashboard — Security Overview
# ---------------------------------------------------------------------------

def render_dashboard_page(
    model_key: str | None,
    model_info: dict[str, Any] | None,
    models: dict[str, Any],
    metrics: dict[str, Any],
    master_df: pd.DataFrame | None,
    dataset_summary: dict[str, Any] | None,
    diagnostics: dict[str, Any],
    threshold: float,
) -> None:
    render_top_header(
        breadcrumb="Dashboard",
        title="Security Overview",
        subtitle="Monitor phishing detection performance, corpus distribution, and research evaluation metrics.",
        model_info=model_info,
        threshold=threshold,
    )

    render_model_health_card(diagnostics=diagnostics, models=models, always_show_card=True)

    metric_lookup_key = model_key if (model_key and metrics and model_key in metrics) else ("logreg" if metrics and "logreg" in metrics else None)
    m = metrics.get(metric_lookup_key, {}) if (metrics and metric_lookup_key) else {}

    if master_df is not None and not master_df.empty:
        n_total = f"{len(master_df):,}"
        n_phish = int((master_df["label"] == "phishing").sum())
        n_legit = int((master_df["label"] == "legitimate").sum())
        dataset_desc = f"{n_phish:,} phishing • {n_legit:,} legitimate (master.csv)"
    elif dataset_summary and "total_emails" in dataset_summary:
        n_total = f"{int(dataset_summary['total_emails']):,}"
        n_phish = int(dataset_summary.get("phishing_count", 0))
        n_legit = int(dataset_summary.get("legitimate_count", 0))
        dataset_desc = f"{n_phish:,} phishing • {n_legit:,} legitimate (verified summary)"
    else:
        n_total = "Unavailable"
        dataset_desc = "Restore data/processed/master.csv locally"

    n_test = f"{int(m['n_test']):,}" if "n_test" in m else "Unavailable"
    n_train_desc = f"{int(m['n_train']):,} stratified training emails" if "n_train" in m else "Verified split metrics unavailable"

    clf_val = active_model_label(model_info)
    clf_desc = (
        f"Word 1–2 TF-IDF • Cutoff {threshold:.2f}"
        if model_info is not None
        else "Run scripts/05b_train_real.py or sync models/"
    )

    f1_auc = f"{float(m['f1']):.3f} / {float(m['auc']):.3f}" if "f1" in m and "auc" in m else "Unavailable"
    f1_desc = f"Verified {metric_lookup_key} metrics (reports/metrics.json)" if "f1" in m else "Run scripts/05b_train_real.py"

    fpr_95 = f"{float(m['fpr_at_95_recall']):.3f}" if "fpr_at_95_recall" in m else "Unavailable"
    fpr_desc = "Primary false-positive metric at 95% recall" if "fpr_at_95_recall" in m else "Evaluation metrics unavailable"

    row1_html = "".join([
        _kpi_card_html("Pilot Dataset Size", "database", "#2563EB", n_total, dataset_desc),
        _kpi_card_html("Held-Out Test Set", "layers", "#0891B2", n_test, n_train_desc),
        _kpi_card_html("Active Classifier", "cpu", "#2563EB" if model_info else "#D97706", clf_val, clf_desc, value_style="font-size:18px; line-height:1.35;"),
    ])
    row2_html = "".join([
        _kpi_card_html("F1 Score / ROC-AUC", "activity", "#15803D", f1_auc, f1_desc),
        _kpi_card_html("FPR at 95% Recall", "target", "#15803D", fpr_95, fpr_desc),
    ])

    st.markdown(
        f'<div class="pg-kpi-row-3">{row1_html}</div>'
        f'<div class="pg-kpi-row-2">{row2_html}</div>',
        unsafe_allow_html=True,
    )

    # Quick Actions Section cleanly inside bordered card
    with st.container(border=True, key="pg_card_quick_actions"):
        st.markdown(
            f'<div class="pg-card-head"><p class="pg-card-title">{lucide_svg("shield", size=16)} Quick Actions</p>'
            '<span style="font-size:12px; color:#64748B;">Navigate directly to workspace workflows</span></div>',
            unsafe_allow_html=True,
        )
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

    # Analytics Row 1: Dataset Composition (Left) + Model Performance Comparison (Right)
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        with st.container(border=True, key="pg_card_dash_dataset"):
            st.markdown(
                f'<p class="pg-card-title">{lucide_svg("database", size=16)} Email Dataset Composition</p>'
                '<p class="pg-card-sub">Record breakdown across human email corpora and scripted fallback templates.</p>',
                unsafe_allow_html=True,
            )
            comp_df, comp_mode = _get_dataset_composition_df(master_df, dataset_summary)
            if comp_df is not None:
                if comp_mode == "summary":
                    st.caption(
                        "Source: `reports/pilot_dataset_summary.json` (verified aggregate counts; "
                        "`data/processed/master.csv` is excluded from GitHub to avoid redistributing raw email text)."
                    )
                max_y = max(460, int(comp_df["Emails"].max() * 1.15))
                chart_comp = _altair_style(
                    alt.Chart(comp_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=36)
                    .encode(
                        x=alt.X("Source Group:N", title="Source Group", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Emails:Q", title="Email Count", scale=alt.Scale(domain=[0, max_y])),
                        xOffset="Class:N",
                        color=alt.Color(
                            "Class:N",
                            scale=alt.Scale(domain=["Legitimate", "Phishing"], range=["#15803D", "#2563EB"]),
                        ),
                        tooltip=["Source Group:N", "Class:N", "Emails:Q"],
                    )
                    .properties(height=255)
                )
                st.altair_chart(chart_comp, width="stretch")
            else:
                st.info(
                    "Dataset file `data/processed/master.csv` is not available locally. Place downloaded corpora in "
                    "`data/raw/` and run `python scripts/02b_build_master.py` to generate corpus composition data."
                )

    with c_right:
        with st.container(border=True, key="pg_card_dash_perf"):
            st.markdown(
                f'<p class="pg-card-title">{lucide_svg("analytics", size=16)} Model Performance Comparison</p>'
                '<p class="pg-card-sub">Held-out test set (n = 240) F1 score, ROC-AUC, and False Positive Rate at 95% recall.</p>',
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
                if perf_rows:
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
                                    range=["#2563EB", "#15803D"],
                                ),
                            ),
                            tooltip=["Model:N", "Metric:N", alt.Tooltip("Value:Q", format=".3f")],
                        )
                        .properties(height=255)
                    )
                    st.altair_chart(chart_perf, width="stretch")
                else:
                    st.info("No model entries found in `reports/metrics.json`.")
            else:
                st.info("Metrics file `reports/metrics.json` is not available. Run `python scripts/05b_train_real.py` after dataset setup.")

    # Analytics Row 2: Recall vs FPR Safety (Left) + Research Progress (Right)
    c_bot1, c_bot2 = st.columns(2, gap="medium")
    with c_bot1:
        with st.container(border=True, key="pg_card_dash_safety"):
            st.markdown(
                f'<p class="pg-card-title">{lucide_svg("target", size=16)} Recall vs. False-Positive Safety</p>'
                '<p class="pg-card-sub">Achieved recall and false-positive rate measured across 120 legitimate held-out test emails.</p>',
                unsafe_allow_html=True,
            )
            if metrics:
                safety_rows = []
                for k, name in [("logreg", "Logistic Regression"), ("svm", "Calibrated Linear SVM")]:
                    if k in metrics:
                        v = metrics[k]
                        safety_rows.extend([
                            {"Model": name, "Measure": "Recall Achieved", "Score": round(float(v["recall_at_95_fpr"]), 3)},
                            {"Model": name, "Measure": "FPR @ 0.50", "Score": round(float(v.get("fpr_at_default", 0.0)), 3)},
                            {"Model": name, "Measure": "FPR @ 95% Rec", "Score": round(float(v["fpr_at_95_recall"]), 3)},
                        ])
                if safety_rows:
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
                        .properties(height=235)
                    )
                    st.altair_chart(chart_safety, width="stretch")
                else:
                    st.info("No safety evaluation metrics present in `reports/metrics.json`.")
            else:
                st.info("Evaluation metrics are unavailable until `reports/metrics.json` is present.")

    with c_bot2:
        with st.container(border=True, key="pg_card_dash_progress"):
            st.markdown(
                f"""
                <div>
                    <div class="pg-card-head">
                        <p class="pg-card-title">{lucide_svg("check-circle", color="#15803D", size=16)} Research Progress</p>
                        <span class="pg-badge pg-badge-legit">Phase I Complete</span>
                    </div>
                    <p class="pg-card-sub">Separation between verified Phase I deliverables and planned Phase II scope.</p>
                    <div style="margin-bottom:12px;">
                        <span class="pg-badge pg-badge-legit">Completed — Phase I Pilot</span>
                        <ul style="margin:8px 0 0 18px; line-height:1.6; font-size:13.5px;">
                            <li>1,200-email pilot corpus (Nazario, SpamAssassin, fallback templates)</li>
                            <li>TF-IDF + Logistic Regression &amp; Calibrated Linear SVM baselines</li>
                            <li>Rule-based phishing subtype analyzer &amp; PhishGuard AI platform</li>
                        </ul>
                    </div>
                    <div style="border-top:1px solid #E2E8F0; padding-top:10px;">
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

    # Recent Analysis Section — ONLY displayed when real analysis history exists
    history = st.session_state.get("pg_analysis_history", [])
    if history:
        with st.container(border=True, key="pg_card_dash_history"):
            st.markdown(
                f'<p class="pg-card-title">{lucide_svg("mail-search", size=16)} Recent Email Analyses (Current Session)</p>'
                '<p class="pg-card-sub">Live classifications executed in this browser session.</p>',
                unsafe_allow_html=True,
            )
            st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 2: Email Analysis — Investigation Workspace
# ---------------------------------------------------------------------------

def render_email_analysis_page(
    model_key: str | None,
    model_info: dict[str, Any] | None,
    threshold: float,
) -> None:
    render_top_header(
        breadcrumb="Email Analysis",
        title="Email Threat Analysis",
        subtitle="Inspect suspicious messages and examine machine learning classification results and phishing indicators.",
        model_info=model_info,
        threshold=threshold,
    )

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
        st.session_state["pg_input_error"] = ""

    col_left, col_right = st.columns([1.02, 1.0], gap="large")
    model_ready = model_info is not None and model_key is not None

    with col_left:
        with st.container(border=True, key="pg_card_email_input"):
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
                height=250,
                placeholder=(
                    "Paste the email body here for classification (use fictional placeholders; "
                    "never submit real credentials or sensitive personal data)..."
                ),
            )

            b1, b2 = st.columns([1.2, 1.0])
            analyze_clicked = b1.button(
                "Analyze Email",
                key="btn_analyze",
                type="primary",
                width="stretch",
                disabled=not model_ready,
            )
            b2.button("Clear Input", key="btn_clear", type="secondary", on_click=_on_clear, width="stretch")
            if not model_ready:
                st.caption("Email classification is disabled until a trained model artifact is loaded.")

            st.session_state["saved_subject"] = subject
            st.session_state["saved_sender"] = sender
            st.session_state["saved_body"] = body
            st.session_state["saved_sample_choice"] = st.session_state.get("pg_sample_choice", "-- Custom Email Input --")

    if analyze_clicked and model_ready:
        if not body.strip() and not subject.strip():
            st.session_state["pg_submitted"] = False
            st.session_state["pg_input_error"] = "Please enter an email subject or body before running analysis."
        elif len(f"{subject} {body}".split()) < 3:
            st.session_state["pg_submitted"] = False
            st.session_state["pg_input_error"] = "Input is too short for reliable classification. Provide at least 3 words."
        else:
            st.session_state["pg_submitted"] = True
            st.session_state["pg_input_error"] = ""

    with col_right:
        err_msg = st.session_state.get("pg_input_error", "")
        if err_msg:
            st.warning(err_msg)

        if not model_ready:
            st.markdown(
                f"""
                <div class="pg-empty-state">
                    <div style="width:56px; height:56px; border-radius:14px; background:#FFFBEB;
                                border:1px solid #FDE68A; display:flex; align-items:center; justify-content:center;
                                margin-bottom:14px;">
                        {lucide_svg("alert-triangle", color="#D97706", size=28)}
                    </div>
                    <h3 style="margin:0 0 6px 0; color:#172B4D; font-size:17px;">Model Unavailable — Analysis Paused</h3>
                    <p style="margin:0; max-width:360px; font-size:13.5px; color:#64748B; line-height:1.55;">
                        No trained classifier artifact is currently loaded. Follow the setup instructions above to restore
                        <code>models/logreg.pkl</code> and <code>models/svm.pkl</code> before classifying messages.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        if not st.session_state.get("pg_submitted"):
            st.markdown(
                f"""
                <div class="pg-empty-state">
                    <div style="width:56px; height:56px; border-radius:14px; background:#EFF6FF;
                                border:1px solid #BFDBFE; display:flex; align-items:center; justify-content:center;
                                margin-bottom:14px;">
                        {lucide_svg("shield-check", color="#2563EB", size=28)}
                    </div>
                    <h3 style="margin:0 0 6px 0; color:#172B4D; font-size:17px;">Ready for Email Inspection</h3>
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
                record_history=analyze_clicked,
            )


def _render_investigation_results(
    model_key: str,
    model_info: dict[str, Any],
    subject: str,
    body: str,
    sender: str,
    threshold: float,
    record_history: bool = False,
) -> None:
    pipeline = model_info["pipeline"]
    combined = f"Subject: {subject.strip()}\n\n{body.strip()}" if subject.strip() else body.strip()

    try:
        prob_phish = float(pipeline.predict_proba([combined])[0, 1])
    except Exception as exc:
        st.error(
            f"Prediction could not complete cleanly ({type(exc).__name__}: {exc}). "
            "Verify compatible scikit-learn/NumPy versions in Settings."
        )
        return

    is_phish = prob_phish >= threshold
    confidence = prob_phish if is_phish else (1.0 - prob_phish)
    near_boundary = abs(prob_phish - threshold) < 0.12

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
        icon_col, verdict_label = "#15803D", "LEGITIMATE"
        desc = "Model probability is cleanly below the binary phishing threshold."

    if record_history:
        hist = st.session_state.setdefault("pg_analysis_history", [])
        subj_preview = (subject.strip() or body.strip().splitlines()[0])[:56]
        hist.insert(0, {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Message Preview": subj_preview,
            "Model": model_info["short_name"],
            "P(Phishing)": f"{prob_phish:.1%}",
            "Threshold": f"{threshold:.2f}",
            "Verdict": verdict_label,
        })
        del hist[10:]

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

    bar_color = "#DC2626" if is_phish else "#15803D"
    if near_boundary:
        bar_color = "#D97706"
    pct_width = max(2, min(100, int(round(prob_phish * 100))))

    st.markdown(
        f"""
        <div class="pg-card" style="padding:14px 18px;">
            <div class="pg-card-head">
                <p class="pg-card-title" style="font-size:14.5px;">Model Confidence</p>
                <span style="font-size:13px; font-weight:600; color:#172B4D;">P(phishing) = {prob_phish:.1%}</span>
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

    with st.container(border=True, key="pg_card_email_indicators"):
        st.markdown('<p class="pg-card-title" style="font-size:14.5px;">Detected Indicators</p>', unsafe_allow_html=True)
        if general_obs:
            for ob in general_obs:
                st.markdown(f"- {ob}")
        else:
            st.caption("No URL strings, urgent deadline phrases, or sender anomalies detected by surface checks.")

    if is_phish:
        with st.container(border=True, key="pg_card_email_subtypes"):
            st.markdown(
                """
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
                                <strong style="color:#172B4D; font-size:14px;">{html.escape(item.subtype)}</strong>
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
    else:
        st.markdown(
            '<div class="pg-notice"><strong>Relevant Finding:</strong> Classified as LEGITIMATE; '
            "no phishing subtype is assigned. Lowering the threshold in Settings updates only the binary decision.</div>",
            unsafe_allow_html=True,
        )

    with st.container(border=True, key="pg_card_email_attribution"):
        st.markdown(
            '<p class="pg-card-title" style="font-size:14.5px;">Explanation &amp; Evidence (Model Feature Attribution)</p>'
            '<p class="pg-card-desc">Model-level TF-IDF lexical weights supporting this assessment. '
            "These statistical weights reflect pilot training correlations and are not definitive proof of intent.</p>",
            unsafe_allow_html=True,
        )
        _render_attribution_chart(model_key=model_key, pipeline=pipeline, combined_text=combined)


def _render_attribution_chart(model_key: str, pipeline: Any, combined_text: str) -> None:
    try:
        steps = getattr(pipeline, "named_steps", {})
        tfidf = steps.get("tfidf")
        clf = steps.get("clf")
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
    except Exception as exc:
        st.warning(f"Feature attribution could not be extracted ({type(exc).__name__}: {exc}).")
        return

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
                    range=["#DC2626", "#15803D"],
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
    model_info: dict[str, Any] | None,
    metrics: dict[str, Any],
    master_df: pd.DataFrame | None,
    dataset_summary: dict[str, Any] | None,
) -> None:
    render_top_header(
        breadcrumb="Analytics",
        title="Research Intelligence",
        subtitle="Interactive evaluation curves, confusion matrices, threshold sweeps, and pilot corpus distributions.",
        model_info=model_info,
        threshold=float(st.session_state["pg_threshold"]),
    )

    with st.container(border=True, key="pg_card_analytics_filters"):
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

    with st.expander("Export Reports & Evaluation Artifacts"):
        d1, d2, d3, d4 = st.columns(4)
        metrics_file = repo_root / "reports" / "metrics.json"
        if metrics_file.is_file():
            d1.download_button(
                "Download metrics.json",
                data=metrics_file.read_bytes(),
                file_name="metrics.json",
                mime="application/json",
                width="stretch",
            )
        if master_df is not None and not master_df.empty:
            summary_csv = master_df.groupby(["label", "author_type", "generator"]).size().reset_index(name="count").to_csv(index=False)
            d2.download_button(
                "Dataset Summary CSV",
                data=summary_csv,
                file_name="pilot_dataset_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        elif (repo_root / "reports" / "pilot_dataset_summary.json").is_file():
            d2.download_button(
                "Dataset Summary JSON",
                data=(repo_root / "reports" / "pilot_dataset_summary.json").read_bytes(),
                file_name="pilot_dataset_summary.json",
                mime="application/json",
                width="stretch",
            )
        roc_png = repo_root / "reports" / "figures" / "roc_logreg.png"
        if roc_png.is_file():
            d3.download_button(
                "ROC Plot (PNG)",
                data=roc_png.read_bytes(),
                file_name="roc_logreg.png",
                mime="image/png",
                width="stretch",
            )
        pdf_rep = repo_root / "reports" / "PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT_FINAL.pdf"
        if pdf_rep.is_file():
            d4.download_button(
                "Phase I Report (PDF)",
                data=pdf_rep.read_bytes(),
                file_name="PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT_FINAL.pdf",
                mime="application/pdf",
                width="stretch",
            )

    if master_df is None or master_df.empty or not models:
        st.info(
            "Live holdout threshold sweep requires both local `data/processed/master.csv` and trained `.pkl` models. "
            "Displaying verified Phase I evaluation metrics and static diagnostic figures from `reports/metrics.json` "
            "and `reports/figures/`."
        )
        if metrics:
            with st.container(border=True, key="pg_card_analytics_metrics_tbl"):
                st.markdown('<p class="pg-card-title">Verified Phase I Pilot Metrics</p>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(metrics).T.reset_index(names="Model"), width="stretch", hide_index=True)

        fig_dir = repo_root / "reports" / "figures"
        for (l_fn, l_cap), (r_fn, r_cap) in [
            (("fig_dataset_composition.png", "Pilot Dataset Composition (n = 1,200)"), ("fig_model_comparison.png", "Pilot Model Performance Comparison")),
            (("confusion_logreg.png", "Confusion Matrix — Logistic Regression"), ("confusion_svm.png", "Confusion Matrix — Calibrated Linear SVM")),
            (("roc_logreg.png", "ROC Curve — Logistic Regression"), ("roc_svm.png", "ROC Curve — Calibrated Linear SVM")),
            (("pr_logreg.png", "Precision–Recall — Logistic Regression"), ("pr_svm.png", "Precision–Recall — Calibrated Linear SVM")),
        ]:
            l_path, r_path = fig_dir / l_fn, fig_dir / r_fn
            if l_path.is_file() or r_path.is_file():
                c_a, c_b = st.columns(2, gap="medium")
                if l_path.is_file():
                    with c_a:
                        with st.container(border=True, key=f"pg_card_fig_{l_fn}"):
                            st.image(str(l_path), caption=l_cap, width="stretch")
                if r_path.is_file():
                    with c_b:
                        with st.container(border=True, key=f"pg_card_fig_{r_fn}"):
                            st.image(str(r_path), caption=r_cap, width="stretch")

        if view_focus in {"All Analytics", "Dataset & Token Length"} and dataset_summary:
            _render_dataset_charts(master_df=master_df, dataset_summary=dataset_summary)
        return

    try:
        X = master_df["text"].fillna("").astype(str).tolist()
        y = (master_df["label"].astype(str) == "phishing").astype(int).to_numpy()
        _xtr, X_te, _ytr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

        active_models: list[tuple[str, str, np.ndarray]] = []
        if model_filter in {"All Models", "Logistic Regression"} and "logreg" in models:
            active_models.append(("logreg", "Logistic Regression", models["logreg"]["pipeline"].predict_proba(X_te)[:, 1]))
        if model_filter in {"All Models", "Calibrated Linear SVM"} and "svm" in models:
            active_models.append(("svm", "Calibrated Linear SVM", models["svm"]["pipeline"].predict_proba(X_te)[:, 1]))
    except Exception as exc:
        st.error(f"Could not compute interactive holdout curves ({type(exc).__name__}: {exc}).")
        return

    if not active_models:
        st.warning("No matching trained model is currently loaded for the selected filter.")
        return

    # 1. Confusion Matrices & Threshold Sweep
    if view_focus in {"All Analytics", "Confusion & FPR"}:
        cols_cm = st.columns(len(active_models), gap="medium")
        for col_box, (_k, name, probs) in zip(cols_cm, active_models):
            with col_box:
                with st.container(border=True, key=f"pg_card_cm_{_k}"):
                    y_pred = (probs >= eval_thr).astype(int)
                    cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
                    tn, fp, fn, tp = cm.ravel()
                    fpr_val = fp / (fp + tn) if (fp + tn) else 0.0
                    rec_val = tp / (tp + fn) if (tp + fn) else 0.0
                    f1_val = f1_score(y_te, y_pred, zero_division=0)

                    st.markdown(
                        f'<p class="pg-card-title">Confusion Matrix — {html.escape(name)} (Thr {eval_thr:.2f})</p>'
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
                        color=alt.condition(alt.datum.Count > 60, alt.value("#FFFFFF"), alt.value("#172B4D")),
                    )
                    st.altair_chart(_altair_style((rect + text).properties(height=230)), width="stretch")

        with st.container(border=True, key="pg_card_analytics_sweep"):
            st.markdown(
                '<p class="pg-card-title">Threshold Sensitivity &amp; False-Positive Rate Analysis</p>'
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
                .properties(height=255)
            )
            st.altair_chart(chart_sw, width="stretch")

    # 2. ROC & Precision-Recall Curves
    if view_focus in {"All Analytics", "ROC & Precision-Recall"}:
        c_roc, c_pr = st.columns(2, gap="medium")
        with c_roc:
            with st.container(border=True, key="pg_card_analytics_roc"):
                st.markdown('<p class="pg-card-title">ROC Curve (Interactive)</p><p class="pg-card-sub">True Positive Rate vs. False Positive Rate on held-out test set.</p>', unsafe_allow_html=True)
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
                        color=alt.Color("Model:N", scale=alt.Scale(domain=["Logistic Regression", "Calibrated Linear SVM"], range=["#2563EB", "#15803D"])),
                        tooltip=["Model:N", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f"), alt.Tooltip("Threshold:Q", format=".3f")],
                    )
                    .properties(height=265)
                )
                st.altair_chart(chart_roc, width="stretch")

        with c_pr:
            with st.container(border=True, key="pg_card_analytics_pr"):
                st.markdown('<p class="pg-card-title">Precision–Recall Curve (Interactive)</p><p class="pg-card-sub">Precision stability relative to the 95% recall target.</p>', unsafe_allow_html=True)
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
                        color=alt.Color("Model:N", scale=alt.Scale(domain=["Logistic Regression", "Calibrated Linear SVM"], range=["#2563EB", "#15803D"])),
                        tooltip=["Model:N", alt.Tooltip("Recall:Q", format=".3f"), alt.Tooltip("Precision:Q", format=".3f")],
                    )
                )
                rule_95 = alt.Chart(pd.DataFrame({"x": [0.95]})).mark_rule(color="#DC2626", strokeDash=[5, 4]).encode(x="x:Q")
                st.altair_chart(_altair_style((line_pr + rule_95).properties(height=265)), width="stretch")

    # 3. Dataset Distribution & Token Length Analysis
    if view_focus in {"All Analytics", "Dataset & Token Length"}:
        _render_dataset_charts(master_df=master_df, dataset_summary=dataset_summary)


def _render_dataset_charts(master_df: pd.DataFrame | None, dataset_summary: dict[str, Any] | None) -> None:
    c_d1, c_d2 = st.columns(2, gap="medium")
    with c_d1:
        with st.container(border=True, key="pg_card_analytics_sources"):
            st.markdown('<p class="pg-card-title">Dataset Source Breakdown</p><p class="pg-card-sub">Distribution across human corpora and scripted fallback templates.</p>', unsafe_allow_html=True)
            if master_df is not None and not master_df.empty:
                src_df = master_df.groupby(["source", "label"]).size().reset_index(name="Count")
            elif dataset_summary and dataset_summary.get("source_counts"):
                src_df = pd.DataFrame(dataset_summary["source_counts"]).rename(columns={"count": "Count"})
            else:
                src_df = None

            if src_df is not None and not src_df.empty:
                src_df["Label"] = src_df["label"].str.capitalize()
                chart_src = _altair_style(
                    alt.Chart(src_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=34)
                    .encode(
                        x=alt.X("source:N", title="Corpus Source", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Count:Q", title="Emails"),
                        color=alt.Color("Label:N", scale=alt.Scale(domain=["Legitimate", "Phishing"], range=["#15803D", "#2563EB"])),
                        tooltip=["source:N", "Label:N", "Count:Q"],
                    )
                    .properties(height=250)
                )
                st.altair_chart(chart_src, width="stretch")
            else:
                st.info("Dataset source counts unavailable.")

    with c_d2:
        with st.container(border=True, key="pg_card_analytics_tokens"):
            st.markdown('<p class="pg-card-title">Token-Length Distribution</p><p class="pg-card-sub">Whitespace token count histogram motivating Phase II quantile matching (80–250 tokens).</p>', unsafe_allow_html=True)
            if master_df is not None and not master_df.empty:
                len_df = master_df[["token_length", "author_type"]].copy()
                len_df["Source"] = len_df["author_type"].map({"human": "Human Corpora", "llm": "Template Fallback"})
                chart_len = _altair_style(
                    alt.Chart(len_df)
                    .mark_bar(opacity=0.84)
                    .encode(
                        x=alt.X("token_length:Q", bin=alt.Bin(step=25), title="Whitespace Token Length"),
                        y=alt.Y("count():Q", title="Email Count"),
                        color=alt.Color("Source:N", scale=alt.Scale(domain=["Human Corpora", "Template Fallback"], range=["#2563EB", "#15803D"])),
                        tooltip=["Source:N", "count():Q"],
                    )
                    .properties(height=250)
                )
                st.altair_chart(chart_len, width="stretch")
            elif dataset_summary and dataset_summary.get("token_length_bins"):
                bins_df = pd.DataFrame(dataset_summary["token_length_bins"])
                bins_df["Source"] = bins_df["author_type"].map({"human": "Human Corpora", "llm": "Template Fallback"})
                bins_df["Range"] = bins_df["bin_start"].astype(str) + "–" + bins_df["bin_end"].astype(str)
                chart_len = _altair_style(
                    alt.Chart(bins_df)
                    .mark_bar(opacity=0.85, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("bin_start:O", title="Whitespace Token Length Bin Start"),
                        y=alt.Y("count:Q", title="Email Count"),
                        color=alt.Color("Source:N", scale=alt.Scale(domain=["Human Corpora", "Template Fallback"], range=["#2563EB", "#15803D"])),
                        tooltip=["Source:N", "Range:N", "count:Q"],
                    )
                    .properties(height=250)
                )
                st.altair_chart(chart_len, width="stretch")
            else:
                st.info("Token length distribution unavailable.")


# ---------------------------------------------------------------------------
# Page 4: Model Information
# ---------------------------------------------------------------------------

def render_model_info_page(
    models: dict[str, Any],
    model_info: dict[str, Any] | None,
    metrics: dict[str, Any],
    model_cfg: dict[str, Any],
    diagnostics: dict[str, Any],
) -> None:
    render_top_header(
        breadcrumb="Model Information",
        title="Model Intelligence & Architecture",
        subtitle="Technical pipeline design, hyperparameter specifications, subtype separation, and Phase II scope.",
        model_info=model_info,
        threshold=float(st.session_state["pg_threshold"]),
    )

    with st.container(border=True, key="pg_card_model_arch"):
        st.markdown(
            """
            <p class="pg-card-title">Classification &amp; Independent Subtype Architecture</p>
            <p class="pg-card-desc">Binary ML scoring runs independently from rule-based phishing pattern analysis.</p>
            <div class="pg-arch-wrap">
                <svg viewBox="0 0 920 210" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                            <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563EB"/>
                        </marker>
                        <marker id="arr_gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                            <path d="M 0 1 L 10 5 L 0 9 z" fill="#0891B2"/>
                        </marker>
                    </defs>
                    <rect x="10" y="24" width="150" height="66" rx="10" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>
                    <text x="85" y="52" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#172B4D">Email Input</text>
                    <text x="85" y="70" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#64748B">Subject + Body</text>

                    <line x1="160" y1="57" x2="195" y2="57" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr)"/>

                    <rect x="198" y="24" width="155" height="66" rx="10" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>
                    <text x="275" y="52" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#172B4D">Text Preprocessing</text>
                    <text x="275" y="70" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#64748B">Clean &amp; Normalize</text>

                    <line x1="353" y1="57" x2="388" y2="57" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr)"/>

                    <rect x="391" y="24" width="160" height="66" rx="10" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.5"/>
                    <text x="471" y="52" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#172B4D">TF-IDF Vectorization</text>
                    <text x="471" y="70" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#2563EB">Word 1–2-grams (20k)</text>

                    <line x1="551" y1="57" x2="586" y2="57" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr)"/>

                    <rect x="589" y="24" width="150" height="66" rx="10" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.5"/>
                    <text x="664" y="52" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#172B4D">ML Classification</text>
                    <text x="664" y="70" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#2563EB">LR / Calibrated SVM</text>

                    <line x1="739" y1="57" x2="774" y2="57" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr)"/>

                    <rect x="777" y="24" width="133" height="66" rx="10" fill="#2563EB"/>
                    <text x="843" y="51" text-anchor="middle" font-family="Inter,sans-serif" font-size="12.5" font-weight="700" fill="#FFFFFF">Binary Verdict</text>
                    <text x="843" y="69" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#DBEAFE">Phishing / Legitimate</text>

                    <path d="M 85 90 L 85 153 L 240 153" fill="none" stroke="#0891B2" stroke-width="1.7" stroke-dasharray="4 3" marker-end="url(#arr_gray)"/>
                    <rect x="244" y="120" width="275" height="66" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.4"/>
                    <text x="381" y="148" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#172B4D">Independent Subtype Analysis</text>
                    <text x="381" y="166" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#64748B">Rule-based pattern matching (no ML probability mixing)</text>

                    <line x1="519" y1="153" x2="586" y2="153" stroke="#0891B2" stroke-width="1.7" stroke-dasharray="4 3" marker-end="url(#arr_gray)"/>

                    <rect x="590" y="120" width="320" height="66" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.4"/>
                    <text x="750" y="148" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="600" fill="#172B4D">Phishing Pattern Indicators</text>
                    <text x="750" y="166" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#64748B">Observed evidence, match strength &amp; inferred intent</text>
                </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        lr_cfg = model_cfg.get("baseline_lr", {})
        svm_cfg = model_cfg.get("baseline_svm", {})
        badge_cls = "pg-badge-legit" if models else "pg-badge-warn"
        badge_txt = f"{len(models)} Loaded" if models else "Setup Needed"
        with st.container(border=True, key="pg_card_model_phase1"):
            st.markdown(
                f"""
                <div>
                    <div class="pg-card-head">
                        <p class="pg-card-title">{lucide_svg("check-circle", color="#15803D" if models else "#D97706", size=16)} Implemented Phase I Models</p>
                        <span class="pg-badge {badge_cls}">{badge_txt}</span>
                    </div>
                    <p class="pg-card-desc">Trained via <code>scripts/05b_train_real.py</code> on 960 stratified training emails.</p>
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
        with st.container(border=True, key="pg_card_model_phase2"):
            st.markdown(
                f"""
                <div>
                    <div class="pg-card-head">
                        <p class="pg-card-title">{lucide_svg("layers", color="#2563EB", size=16)} Planned Phase II Extensions</p>
                        <span class="pg-badge pg-badge-blue">Planned — Not Executed</span>
                    </div>
                    <p class="pg-card-desc">Scaffolded in <code>configs/models.yaml</code> and <code>scripts/06–11</code> for Phase II execution.</p>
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

    with st.container(border=True, key="pg_card_model_paths"):
        st.markdown('<p class="pg-card-title">Artifact &amp; Path Verification</p>', unsafe_allow_html=True)
        rows = []
        for s in diagnostics["model_statuses"]:
            rows.append({
                "Model": s["name"],
                "Status": s["status"],
                "Size (KB)": f"{s['size_kb']:.1f}" if s["size_kb"] is not None else "—",
                "Resolved Path": str(s["path"]),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 5: Settings
# ---------------------------------------------------------------------------

def render_settings_page(
    models: dict[str, Any],
    model_info: dict[str, Any] | None,
    model_cfg: dict[str, Any],
    diagnostics: dict[str, Any],
) -> None:
    render_top_header(
        breadcrumb="Settings",
        title="Platform Settings",
        subtitle="Configure active classifier selection, binary threshold, and verify cross-platform runtime health.",
        model_info=model_info,
        threshold=float(st.session_state["pg_threshold"]),
        show_settings_shortcut=False,
    )

    keys = list(models.keys())
    has_models = len(keys) > 0
    cur_key = st.session_state.get("pg_model_key")
    cur_idx = keys.index(cur_key) if (has_models and cur_key in keys) else 0

    def _on_model_change() -> None:
        if models and st.session_state.get("pg_model_select") in models:
            st.session_state["pg_model_key"] = st.session_state["pg_model_select"]
            st.session_state["pg_settings_saved"] = (
                f"Active classifier switched to {models[st.session_state['pg_model_key']]['name']}."
            )

    def _on_thr_change() -> None:
        st.session_state["pg_threshold"] = float(st.session_state["pg_thr_slider"])
        st.session_state["pg_settings_saved"] = f"Binary decision threshold updated to {st.session_state['pg_threshold']:.2f}."

    def _on_reset_thr() -> None:
        st.session_state["pg_threshold"] = 0.50
        st.session_state["pg_thr_slider"] = 0.50
        st.session_state["pg_settings_saved"] = "Binary decision threshold reset to default (0.50)."

    c_left, c_right = st.columns([1.1, 1.0], gap="large")
    with c_left:
        with st.container(border=True, key="pg_card_settings_controls"):
            st.markdown(
                f'<p class="pg-card-title">{lucide_svg("settings", size=17)} Detection &amp; Threshold Controls</p>'
                '<p class="pg-card-desc">Changes apply immediately to Email Analysis and Dashboard KPIs.</p>',
                unsafe_allow_html=True,
            )
            if has_models:
                st.selectbox(
                    "Active Classification Model",
                    options=keys,
                    index=cur_idx,
                    key="pg_model_select",
                    on_change=_on_model_change,
                    format_func=lambda k: models[k]["name"],
                )
            else:
                st.selectbox(
                    "Active Classification Model",
                    options=["No trained models loaded"],
                    index=0,
                    disabled=True,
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

    with c_right:
        seed_val = model_cfg.get("seed", 42)
        rt = diagnostics["runtime_info"]
        artifact_label = (
            f"<code>{html.escape(model_info['path'].name)}</code> ({model_info['size_kb']} KB)"
            if model_info is not None
            else "Unavailable"
        )
        with st.container(border=True, key="pg_card_settings_env"):
            st.markdown(
                f"""
                <div>
                    <p class="pg-card-title">{lucide_svg("cpu", size=17)} Model &amp; Runtime Environment</p>
                    <p class="pg-card-desc">Verified runtime parameters from pathlib resolution and configs/models.yaml.</p>
                    <table style="width:100%; border-collapse:collapse; font-size:13px;">
                        <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:7px 4px; color:#64748B;">Active Artifact</td>
                            <td style="padding:7px 4px; font-weight:600; color:#172B4D; text-align:right;">{artifact_label}</td>
                        </tr>
                        <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:7px 4px; color:#64748B;">Operating System</td>
                            <td style="padding:7px 4px; font-weight:600; color:#172B4D; text-align:right;">{html.escape(rt['os'])}</td>
                        </tr>
                        <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:7px 4px; color:#64748B;">Python / scikit-learn</td>
                            <td style="padding:7px 4px; font-weight:600; color:#172B4D; text-align:right;">{html.escape(rt['python'])} / {html.escape(rt['scikit_learn'])}</td>
                        </tr>
                        <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:7px 4px; color:#64748B;">Random Seed</td>
                            <td style="padding:7px 4px; font-weight:600; color:#172B4D; text-align:right;">{seed_val}</td>
                        </tr>
                        <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:7px 4px; color:#64748B;">Dataset Corpus</td>
                            <td style="padding:7px 4px; font-weight:600; color:#172B4D; text-align:right;">{"Local master.csv" if diagnostics["master_exists"] else ("Summary JSON fallback" if diagnostics["summary_exists"] else "Missing")}</td>
                        </tr>
                        <tr>
                            <td style="padding:7px 4px; color:#64748B;">Application Version</td>
                            <td style="padding:7px 4px; font-weight:600; color:#172B4D; text-align:right;">v1.2.2</td>
                        </tr>
                    </table>
                    <div style="margin-top:12px; padding-top:10px; border-top:1px solid #E2E8F0; font-size:12px; color:#64748B; word-break:break-word;">
                        <strong>Project Root:</strong> <code>{html.escape(str(diagnostics['repo_root']))}</code><br/>
                        <strong>Repository:</strong> https://github.com/kamalesh151207/Phishing_LLM_Shift
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
