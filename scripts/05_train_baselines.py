"""Script 05: Train Baseline A (TF-IDF+LR), Baseline B (TF-IDF+LinearSVM), Style-Only, and Tabular-Full models."""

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
from phishing_detector.models import (
    build_style_classifier,
    build_tfidf_linearsvm,
    build_tfidf_logreg,
    load_artifact,
    save_artifact,
)
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def encode_labels(series: pd.Series) -> np.ndarray:
    return (series.astype(str) == "phishing").astype(int).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline classical ML phishing detectors.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--feat-config", default="configs/features.yaml")
    parser.add_argument("--model-config", default="configs/models.yaml")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    feat_cfg = load_yaml(args.feat_config)
    model_cfg = load_yaml(args.model_config)
    seed = int(model_cfg.get("seed", 42))
    set_seed(seed)
    logger = get_logger("05_train_baselines", "reports/logs/05_train_baselines.log")

    root = project_root()
    splits_path = root / data_cfg["paths"]["splits_dir"] / "in_generator_splits.csv"
    bundle_path = root / feat_cfg["output_paths"]["feature_bundle"]
    if not splits_path.exists() or not bundle_path.exists():
        logger.error("Missing splits or feature bundle. Run scripts 03 and 04 first.")
        sys.exit(1)

    df = pd.read_csv(splits_path)
    extractor: PhishingFeatureExtractor = load_artifact(bundle_path)
    artifacts_dir = root / model_cfg["artifacts_dir"]
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    if val_df.empty:
        val_df = train_df
    if test_df.empty:
        test_df = val_df

    y_train = encode_labels(train_df["label"])
    y_val = encode_labels(val_df["label"])
    y_test = encode_labels(test_df["label"])

    x_tr_tfidf = extractor.transform_tfidf(train_df["text"].fillna(""))
    x_va_tfidf = extractor.transform_tfidf(val_df["text"].fillna(""))
    x_te_tfidf = extractor.transform_tfidf(test_df["text"].fillna(""))

    x_tr_style = extractor.transform_style(train_df["text"].fillna(""))
    x_va_style = extractor.transform_style(val_df["text"].fillna(""))
    x_te_style = extractor.transform_style(test_df["text"].fillna(""))

    x_tr_all = extractor.transform_all_tabular(train_df["text"].fillna(""))
    x_va_all = extractor.transform_all_tabular(val_df["text"].fillna(""))
    x_te_all = extractor.transform_all_tabular(test_df["text"].fillna(""))

    results: dict[str, dict[str, object]] = {}

    # Baseline A: TF-IDF + Logistic Regression
    lr_clf = build_tfidf_logreg(model_cfg, seed=seed)
    lr_clf.fit(x_tr_tfidf, y_train)
    save_artifact(lr_clf, artifacts_dir / "tfidf_logreg.joblib")
    results["tfidf_logreg"] = {
        "val": compute_classification_metrics(y_val, lr_clf.predict_proba(x_va_tfidf)[:, 1]),
        "test": compute_classification_metrics(y_test, lr_clf.predict_proba(x_te_tfidf)[:, 1]),
    }

    # Baseline B: TF-IDF + Linear SVM (calibrated)
    svm_clf = build_tfidf_linearsvm(model_cfg, seed=seed)
    # Adjust cv if tiny smoke split has <3 per class
    min_class_count = int(min(np.bincount(y_train))) if len(np.unique(y_train)) == 2 else 0
    if min_class_count < getattr(svm_clf, "cv", 3):
        svm_clf.cv = max(2, min_class_count)
    if min_class_count >= 2:
        svm_clf.fit(x_tr_tfidf, y_train)
        save_artifact(svm_clf, artifacts_dir / "tfidf_linearsvm.joblib")
        results["tfidf_linearsvm"] = {
            "val": compute_classification_metrics(y_val, svm_clf.predict_proba(x_va_tfidf)[:, 1]),
            "test": compute_classification_metrics(y_test, svm_clf.predict_proba(x_te_tfidf)[:, 1]),
        }
    else:
        logger.warning("Insufficient class count (%d) for CalibratedClassifierCV on LinearSVM.", min_class_count)

    # Style-only classifier (XGBoost or Logistic Regression fallback)
    style_clf, style_backend = build_style_classifier(model_cfg, seed=seed)
    style_clf.fit(x_tr_style, y_train)
    save_artifact(style_clf, artifacts_dir / "style_only_clf.joblib")
    results["style_only"] = {
        "backend": style_backend,
        "val": compute_classification_metrics(y_val, style_clf.predict_proba(x_va_style)[:, 1]),
        "test": compute_classification_metrics(y_test, style_clf.predict_proba(x_te_style)[:, 1]),
    }

    # Full tabular (TF-IDF + Style + URL) Logistic Regression for Hybrid Fusion & Demo
    tab_clf = build_tfidf_logreg(model_cfg, seed=seed)
    tab_clf.fit(x_tr_all, y_train)
    save_artifact(tab_clf, artifacts_dir / "tabular_full_logreg.joblib")
    val_probs = tab_clf.predict_proba(x_va_all)[:, 1]
    test_probs = tab_clf.predict_proba(x_te_all)[:, 1]
    results["tabular_full_logreg"] = {
        "val": compute_classification_metrics(y_val, val_probs),
        "test": compute_classification_metrics(y_test, test_probs),
    }

    pd.DataFrame({"email_id": val_df["email_id"].values, "y_true": y_val, "p_tabular": val_probs}).to_csv(
        artifacts_dir / "tabular_val_probs.csv", index=False
    )
    pd.DataFrame({"email_id": test_df["email_id"].values, "y_true": y_test, "p_tabular": test_probs}).to_csv(
        artifacts_dir / "tabular_test_probs.csv", index=False
    )

    is_smoke = bool(df["notes"].astype(str).str.contains("SMOKE_TEST_ONLY").any())
    model_card = {
        "stage": "E1_baselines",
        "smoke_test_only": is_smoke,
        "seed": seed,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "results": results,
    }
    save_json(model_card, "reports/logs/05_baselines_results.json")
    logger.info("Baseline training complete. Model card saved to reports/logs/05_baselines_results.json")


if __name__ == "__main__":
    main()
