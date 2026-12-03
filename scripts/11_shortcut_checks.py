"""Script 11: Run E5 shortcut checks (length-only baseline & legitimate-only human-vs-LLM check)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.evaluation import compute_classification_metrics
from phishing_detector.features import PhishingFeatureExtractor
from phishing_detector.models import build_length_only_classifier, build_tfidf_logreg
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E5 shortcut-learning diagnostic checks.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--feat-config", default="configs/features.yaml")
    parser.add_argument("--model-config", default="configs/models.yaml")
    parser.add_argument("--exp-config", default="configs/experiments.yaml")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    feat_cfg = load_yaml(args.feat_config)
    model_cfg = load_yaml(args.model_config)
    exp_cfg = load_yaml(args.exp_config)
    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)
    logger = get_logger("11_shortcut_checks", "reports/logs/11_shortcut_checks.log")

    root = project_root()
    splits_path = root / data_cfg["paths"]["splits_dir"] / "in_generator_splits.csv"
    if not splits_path.exists():
        logger.error("Missing %s. Run scripts/03_build_length_controlled_splits.py first.", splits_path)
        sys.exit(1)

    df = pd.read_csv(splits_path)
    auc_warn = float(exp_cfg["experiments"]["E5_shortcut_checks"]["high_auc_warning_threshold"])
    is_smoke = bool(df["notes"].astype(str).str.contains("SMOKE_TEST_ONLY").any())

    tr = df[df["split"].isin(["train", "val"])]
    te = df[df["split"] == "test"]
    if te.empty:
        te = tr

    # Check 1: Length-only classifier for phishing vs legitimate
    y_tr_len = (tr["label"] == "phishing").astype(int).to_numpy()
    y_te_len = (te["label"] == "phishing").astype(int).to_numpy()
    x_tr_len = tr[["token_length"]].to_numpy(dtype=float)
    x_te_len = te[["token_length"]].to_numpy(dtype=float)

    len_clf = build_length_only_classifier(model_cfg, seed=seed)
    len_clf.fit(x_tr_len, y_tr_len)
    p_te_len = len_clf.predict_proba(x_te_len)[:, 1]
    len_metrics = compute_classification_metrics(y_te_len, p_te_len)
    len_warning = bool(not np.isnan(len_metrics["auc"]) and len_metrics["auc"] >= auc_warn)

    # Check 2: Human-vs-LLM author classification on legitimate-only data
    legit_df = df[df["label"] == "legitimate"]
    legit_tr = legit_df[legit_df["split"].isin(["train", "val"])]
    legit_te = legit_df[legit_df["split"] == "test"]
    if legit_te.empty:
        legit_te = legit_tr

    author_metrics: dict[str, object]
    author_warning = False
    if legit_tr["author_type"].nunique() == 2 and legit_te["author_type"].nunique() == 2:
        ext = PhishingFeatureExtractor(feat_cfg).fit(legit_tr["text"].fillna(""))
        auth_clf = build_tfidf_logreg(model_cfg, seed=seed)
        y_tr_auth = (legit_tr["author_type"] == "llm").astype(int).to_numpy()
        y_te_auth = (legit_te["author_type"] == "llm").astype(int).to_numpy()
        auth_clf.fit(ext.transform_tfidf(legit_tr["text"].fillna("")), y_tr_auth)
        p_te_auth = auth_clf.predict_proba(ext.transform_tfidf(legit_te["text"].fillna("")))[:, 1]
        author_metrics = compute_classification_metrics(y_te_auth, p_te_auth)
        author_warning = bool(not np.isnan(float(author_metrics["auc"])) and float(author_metrics["auc"]) >= auc_warn)
    else:
        author_metrics = {"status": "insufficient_author_classes"}

    payload = {
        "smoke_test_only": is_smoke,
        "high_auc_warning_threshold": auc_warn,
        "length_only_phish_vs_legit": {**len_metrics, "shortcut_risk_warning": len_warning},
        "legitimate_only_human_vs_llm": {**author_metrics, "shortcut_risk_warning": author_warning},
        "metadata_features_used": False,
    }
    save_json(payload, "reports/logs/11_shortcut_checks_results.json")
    logger.info("Shortcut checks completed. High-AUC warnings: length=%s, author=%s", len_warning, author_warning)


if __name__ == "__main__":
    main()
