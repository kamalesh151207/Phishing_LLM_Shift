"""Script 04: Fit TF-IDF on training split and extract TF-IDF, style, and URL features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.features import PhishingFeatureExtractor, extract_engineered_dataframe
from phishing_detector.models import save_artifact
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract TF-IDF, style, and URL features.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--feat-config", default="configs/features.yaml")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    feat_cfg = load_yaml(args.feat_config)
    set_seed(int(feat_cfg.get("seed", 42)))
    logger = get_logger("04_extract_features", "reports/logs/04_extract_features.log")

    root = project_root()
    splits_path = root / data_cfg["paths"]["splits_dir"] / "in_generator_splits.csv"
    if not splits_path.exists():
        logger.error("Missing %s. Run scripts/03_build_length_controlled_splits.py first.", splits_path)
        sys.exit(1)

    df = pd.read_csv(splits_path)
    train_texts = df.loc[df["split"] == "train", "text"].fillna("")
    if len(train_texts) == 0:
        train_texts = df["text"].fillna("")

    extractor = PhishingFeatureExtractor(feat_cfg).fit(train_texts)
    bundle_path = root / feat_cfg["output_paths"]["feature_bundle"]
    save_artifact(extractor, bundle_path)

    eng_df = extract_engineered_dataframe(df["text"].fillna(""), cfg=feat_cfg)
    eng_df.insert(0, "email_id", df["email_id"].values)
    eng_df.insert(1, "label", df["label"].values)
    eng_df.insert(2, "generator", df["generator"].values)
    eng_df.insert(3, "split", df["split"].values)
    summary_path = root / feat_cfg["output_paths"]["feature_summary_csv"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    eng_df.to_csv(summary_path, index=False)

    logger.info(
        "Saved feature extractor bundle (%d TF-IDF dims) to %s and engineered features to %s",
        len(extractor.get_tfidf_feature_names()),
        bundle_path,
        summary_path,
    )
    save_json(
        {
            "n_rows": int(len(df)),
            "n_tfidf_features": len(extractor.get_tfidf_feature_names()),
            "n_style_features": 13,
            "n_url_features": 6,
        },
        "reports/logs/04_feature_summary.json",
    )


if __name__ == "__main__":
    main()
