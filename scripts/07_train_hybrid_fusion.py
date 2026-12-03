"""Script 07: Train hybrid late-fusion detector combining tabular (TF-IDF+Style+URL) and DistilBERT probabilities."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.evaluation import compute_classification_metrics
from phishing_detector.models import HybridLateFusionModel, save_artifact
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train late-fusion hybrid phishing detector.")
    parser.add_argument("--model-config", default="configs/models.yaml")
    args = parser.parse_args()

    model_cfg = load_yaml(args.model_config)
    seed = int(model_cfg.get("seed", 42))
    set_seed(seed)
    logger = get_logger("07_hybrid_fusion", "reports/logs/07_train_hybrid_fusion.log")

    root = project_root()
    artifacts_dir = root / model_cfg["artifacts_dir"]
    tab_val_p = artifacts_dir / "tabular_val_probs.csv"
    tab_test_p = artifacts_dir / "tabular_test_probs.csv"
    bert_val_p = artifacts_dir / "distilbert_val_probs.csv"
    bert_test_p = artifacts_dir / "distilbert_test_probs.csv"

    if not tab_val_p.exists() or not tab_test_p.exists():
        logger.error("Missing tabular probability outputs. Run scripts/05_train_baselines.py first.")
        sys.exit(1)

    tab_val = pd.read_csv(tab_val_p)
    tab_test = pd.read_csv(tab_test_p)

    hybrid = HybridLateFusionModel(alpha_tabular=float(model_cfg["hybrid_fusion"]["default_alpha_tabular"]))
    if bert_val_p.exists() and bert_test_p.exists():
        bert_val = pd.read_csv(bert_val_p)
        bert_test = pd.read_csv(bert_test_p)
        hybrid.fit_meta(tab_val["p_tabular"].to_numpy(), bert_val["p_bert"].to_numpy(), tab_val["y_true"].to_numpy(), seed=seed)
        val_prob = hybrid.predict_proba_positive(tab_val["p_tabular"].to_numpy(), bert_val["p_bert"].to_numpy())
        test_prob = hybrid.predict_proba_positive(tab_test["p_tabular"].to_numpy(), bert_test["p_bert"].to_numpy())
        mode = "tabular_plus_distilbert_meta_lr"
    else:
        logger.warning(
            "DistilBERT probabilities not found; saving tabular-only fallback fusion model. "
            "Run scripts/06_train_distilbert.py for full two-branch fusion."
        )
        val_prob = hybrid.predict_proba_positive(tab_val["p_tabular"].to_numpy(), None)
        test_prob = hybrid.predict_proba_positive(tab_test["p_tabular"].to_numpy(), None)
        mode = "tabular_only_fallback"

    save_artifact(hybrid, artifacts_dir / "hybrid_fusion.joblib")
    save_json(
        {
            "mode": mode,
            "val": compute_classification_metrics(tab_val["y_true"].to_numpy(), val_prob),
            "test": compute_classification_metrics(tab_test["y_true"].to_numpy(), test_prob),
        },
        "reports/logs/07_hybrid_results.json",
    )
    logger.info("Hybrid fusion model (%s) saved to %s", mode, artifacts_dir / "hybrid_fusion.joblib")


if __name__ == "__main__":
    main()
