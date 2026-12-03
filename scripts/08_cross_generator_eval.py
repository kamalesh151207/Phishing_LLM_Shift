"""Script 08: Evaluate E1 (in-generator) and E2 (leave-one-generator-out) cross-generator transfer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.evaluation import bootstrap_ci, compute_classification_metrics, compute_f1_drop
from phishing_detector.features import PhishingFeatureExtractor
from phishing_detector.models import build_tfidf_logreg
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def encode_labels(series: pd.Series) -> np.ndarray:
    return (series.astype(str) == "phishing").astype(int).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1 in-generator and E2 LOGO cross-generator evaluation.")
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
    logger = get_logger("08_cross_generator", "reports/logs/08_cross_generator_eval.log")

    root = project_root()
    splits_dir = root / data_cfg["paths"]["splits_dir"]
    in_gen_path = splits_dir / "in_generator_splits.csv"
    if not in_gen_path.exists():
        logger.error("Missing %s. Run scripts/03_build_length_controlled_splits.py first.", in_gen_path)
        sys.exit(1)

    in_gen_df = pd.read_csv(in_gen_path)
    n_boot = int(exp_cfg["bootstrap"]["n_resamples"])
    target_recall = float(exp_cfg["primary_metric"]["target_recall"])

    rows: list[dict[str, object]] = []

    # E1: In-generator train/test per generator
    for gen in exp_cfg["experiments"]["E1_in_generator"]["generators"]:
        sub = in_gen_df[in_gen_df["generator"] == gen]
        tr = sub[sub["split"].isin(["train", "val"])]
        te = sub[sub["split"] == "test"]
        if len(tr) < 4 or len(te) < 2 or tr["label"].nunique() < 2 or te["label"].nunique() < 2:
            logger.warning("E1 generator '%s' lacks sufficient balanced rows; skipping.", gen)
            continue
        ext = PhishingFeatureExtractor(feat_cfg).fit(tr["text"].fillna(""))
        clf = build_tfidf_logreg(model_cfg, seed=seed)
        clf.fit(ext.transform_all_tabular(tr["text"].fillna("")), encode_labels(tr["label"]))
        y_te = encode_labels(te["label"])
        p_te = clf.predict_proba(ext.transform_all_tabular(te["text"].fillna("")))[:, 1]
        m = compute_classification_metrics(y_te, p_te, target_recall=target_recall)
        ci_lo, ci_hi = bootstrap_ci(y_te, p_te, lambda yt, yp: compute_classification_metrics(yt, yp)["f1"], n_resamples=n_boot, seed=seed)
        rows.append(
            {
                "regime": "E1_in_generator",
                "train_generators": gen,
                "test_generator": gen,
                "model": "tabular_full_logreg",
                **m,
                "f1_ci_low": ci_lo,
                "f1_ci_high": ci_hi,
                "cross_generator_f1_drop_pp": 0.0,
            }
        )

    # E2: Leave-one-generator-out
    for held_out in exp_cfg["experiments"]["E2_leave_one_generator_out"]["held_out_llm_generators"]:
        logo_path = splits_dir / f"logo_{held_out}.csv"
        if not logo_path.exists():
            continue
        ldf = pd.read_csv(logo_path)
        tr = ldf[ldf["split"].isin(["train", "val"])]
        te = ldf[ldf["split"] == "test"]
        if len(tr) < 4 or len(te) < 2 or tr["label"].nunique() < 2 or te["label"].nunique() < 2:
            logger.warning("E2 LOGO '%s' lacks sufficient balanced rows; skipping.", held_out)
            continue
        ext = PhishingFeatureExtractor(feat_cfg).fit(tr["text"].fillna(""))
        clf = build_tfidf_logreg(model_cfg, seed=seed)
        clf.fit(ext.transform_all_tabular(tr["text"].fillna("")), encode_labels(tr["label"]))

        y_tr_val = encode_labels(tr["label"])
        p_tr_val = clf.predict_proba(ext.transform_all_tabular(tr["text"].fillna("")))[:, 1]
        in_f1 = compute_classification_metrics(y_tr_val, p_tr_val)["f1"]

        y_te = encode_labels(te["label"])
        p_te = clf.predict_proba(ext.transform_all_tabular(te["text"].fillna("")))[:, 1]
        m = compute_classification_metrics(y_te, p_te, target_recall=target_recall)
        ci_lo, ci_hi = bootstrap_ci(y_te, p_te, lambda yt, yp: compute_classification_metrics(yt, yp)["f1"], n_resamples=n_boot, seed=seed)
        rows.append(
            {
                "regime": "E2_LOGO",
                "train_generators": f"all_except_{held_out}",
                "test_generator": held_out,
                "model": "tabular_full_logreg",
                **m,
                "f1_ci_low": ci_lo,
                "f1_ci_high": ci_hi,
                "cross_generator_f1_drop_pp": compute_f1_drop(in_f1, m["f1"]),
            }
        )

    save_json({"rows": rows}, "reports/logs/08_cross_generator_results.json")
    logger.info("Cross-generator evaluation finished (%d rows logged).", len(rows))


if __name__ == "__main__":
    main()
