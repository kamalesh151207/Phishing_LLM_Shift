"""Script 09: Run E3 threshold recalibration on a 10-30% target-generator slice."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.calibration import (
    calibration_gap_reduction,
    find_threshold_fpr_constrained,
    find_threshold_max_f1,
)
from phishing_detector.evaluation import compute_classification_metrics
from phishing_detector.features import PhishingFeatureExtractor
from phishing_detector.models import build_tfidf_logreg
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def encode_labels(series: pd.Series) -> np.ndarray:
    return (series.astype(str) == "phishing").astype(int).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E3 threshold recalibration experiment.")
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
    logger = get_logger("09_recalibration", "reports/logs/09_threshold_recalibration.log")

    root = project_root()
    splits_dir = root / data_cfg["paths"]["splits_dir"]
    target_recall = float(exp_cfg["primary_metric"]["target_recall"])
    target_fpr = float(exp_cfg["primary_metric"]["target_fpr_cap"])

    rows: list[dict[str, object]] = []
    for held_out in exp_cfg["experiments"]["E2_leave_one_generator_out"]["held_out_llm_generators"]:
        logo_path = splits_dir / f"logo_{held_out}.csv"
        if not logo_path.exists():
            continue
        ldf = pd.read_csv(logo_path)
        tr = ldf[ldf["split"].isin(["train", "val"])]
        cal = ldf[ldf["split"] == "calibration"]
        te = ldf[ldf["split"] == "test"]
        if len(tr) < 4 or len(cal) < 2 or len(te) < 2 or cal["label"].nunique() < 2 or te["label"].nunique() < 2:
            logger.warning("Insufficient calibration/test rows for '%s'; skipping.", held_out)
            continue

        ext = PhishingFeatureExtractor(feat_cfg).fit(tr["text"].fillna(""))
        clf = build_tfidf_logreg(model_cfg, seed=seed)
        clf.fit(ext.transform_all_tabular(tr["text"].fillna("")), encode_labels(tr["label"]))

        y_src = encode_labels(tr["label"])
        p_src = clf.predict_proba(ext.transform_all_tabular(tr["text"].fillna("")))[:, 1]
        in_f1 = compute_classification_metrics(y_src, p_src)["f1"]

        y_cal = encode_labels(cal["label"])
        p_cal = clf.predict_proba(ext.transform_all_tabular(cal["text"].fillna("")))[:, 1]
        y_te = encode_labels(te["label"])
        p_te = clf.predict_proba(ext.transform_all_tabular(te["text"].fillna("")))[:, 1]

        m_default = compute_classification_metrics(y_te, p_te, threshold=0.5, target_recall=target_recall)
        thr_f1 = find_threshold_max_f1(y_cal, p_cal)
        m_f1 = compute_classification_metrics(y_te, p_te, threshold=thr_f1, target_recall=target_recall)
        thr_fpr, satisfied = find_threshold_fpr_constrained(y_cal, p_cal, max_fpr=target_fpr, min_recall=target_recall)
        m_fpr = compute_classification_metrics(y_te, p_te, threshold=thr_fpr, target_recall=target_recall)

        rows.append(
            {
                "held_out_generator": held_out,
                "default_threshold": 0.5,
                "default_f1": m_default["f1"],
                "default_fpr": m_default["fpr_at_threshold"],
                "max_f1_threshold": thr_f1,
                "recal_max_f1": m_f1["f1"],
                "recal_max_f1_fpr": m_f1["fpr_at_threshold"],
                "fpr_constrained_threshold": thr_fpr,
                "fpr_constraint_met_on_cal": satisfied,
                "recal_fpr_constrained_recall": m_fpr["recall"],
                "recal_fpr_constrained_fpr": m_fpr["fpr_at_threshold"],
                "gap_reduction_pct": calibration_gap_reduction(in_f1, m_default["f1"], m_f1["f1"]),
            }
        )

    save_json({"rows": rows}, "reports/logs/09_recalibration_results.json")
    logger.info("Threshold recalibration complete (%d rows logged).", len(rows))


if __name__ == "__main__":
    main()
