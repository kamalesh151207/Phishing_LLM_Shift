"""Script 12: Generate CSV tables in reports/tables/ with TBD_AFTER_RUN for unexecuted experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.features import STYLE_FEATURE_NAMES, URL_FEATURE_NAMES
from phishing_detector.utils import get_logger, load_yaml, project_root

TBD = "TBD_AFTER_RUN"


def _has_real_run_log(logs_dir: Path, filename: str) -> dict | None:
    p = logs_dir / filename
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("smoke_test_only") is True:
        return None
    if data.get("mode") in {"SMOKE_TEST_ONLY", "dry_run", "no_raw_data"}:
        return None
    if data.get("status") in {"skipped_missing_dependencies", "no_successful_paraphrases"}:
        return None
    return data


def build_dataset_summary_table() -> pd.DataFrame:
    rows = []
    for author, gen in [("human", "human"), ("llm", "llama"), ("llm", "mistral"), ("llm", "qwen")]:
        for label in ("phishing", "legitimate"):
            rows.append(
                {
                    "author_type": author,
                    "generator": gen,
                    "label": label,
                    "themes_covered": "banking, parcel_delivery, it_support, tax_irs, hr",
                    "raw_count": TBD,
                    "cleaned_count": TBD,
                    "length_controlled_count": TBD,
                    "mean_token_length": TBD,
                    "train_count": TBD,
                    "val_count": TBD,
                    "test_count": TBD,
                }
            )
    return pd.DataFrame(rows)


def build_feature_groups_table() -> pd.DataFrame:
    rows = [
        {
            "feature_group": "Text (Word TF-IDF)",
            "feature_count": "up to 15,000",
            "features_included": "Word 1-2 n-grams (sublinear TF)",
            "metadata_excluded": "Yes (no headers, dates, sender, source)",
        },
        {
            "feature_group": "Text (Char TF-IDF)",
            "feature_count": "up to 15,000",
            "features_included": "Character wb 3-5 n-grams (sublinear TF)",
            "metadata_excluded": "Yes",
        },
        {
            "feature_group": "Stylometric",
            "feature_count": str(len(STYLE_FEATURE_NAMES)),
            "features_included": ", ".join(STYLE_FEATURE_NAMES),
            "metadata_excluded": "Yes",
        },
        {
            "feature_group": "URL Structural",
            "feature_count": str(len(URL_FEATURE_NAMES)),
            "features_included": ", ".join(URL_FEATURE_NAMES),
            "metadata_excluded": "Yes (defanged inspection only)",
        },
        {
            "feature_group": "Shortcut Baseline (Length-Only)",
            "feature_count": "1",
            "features_included": "token_length (diagnostic only, not deployed)",
            "metadata_excluded": "Yes",
        },
    ]
    return pd.DataFrame(rows)


def build_model_configs_table(model_cfg: dict) -> pd.DataFrame:
    rows = [
        {
            "model_id": "baseline_lr",
            "display_name": model_cfg["baseline_lr"]["display_name"],
            "feature_input": "TF-IDF (word 1-2 + char 3-5)",
            "key_hyperparameters": f"C={model_cfg['baseline_lr']['C']}, class_weight=balanced, max_iter={model_cfg['baseline_lr']['max_iter']}",
            "seed": model_cfg["seed"],
        },
        {
            "model_id": "baseline_svm",
            "display_name": model_cfg["baseline_svm"]["display_name"],
            "feature_input": "TF-IDF (word 1-2 + char 3-5)",
            "key_hyperparameters": f"LinearSVC C={model_cfg['baseline_svm']['C']}, sigmoid calibration cv={model_cfg['baseline_svm']['calibration_cv']}",
            "seed": model_cfg["seed"],
        },
        {
            "model_id": "style_only",
            "display_name": model_cfg["style_only"]["display_name"],
            "feature_input": "13 stylometric features",
            "key_hyperparameters": "XGBoost (200 trees, depth 4, lr 0.08) or scaled LR fallback",
            "seed": model_cfg["seed"],
        },
        {
            "model_id": "distilbert",
            "display_name": model_cfg["distilbert"]["display_name"],
            "feature_input": "Cleaned Subject + Body text (max 256 tokens)",
            "key_hyperparameters": f"epochs={model_cfg['distilbert']['epochs']}, lr={model_cfg['distilbert']['learning_rate']}, batch={model_cfg['distilbert']['batch_size']}",
            "seed": model_cfg["seed"],
        },
        {
            "model_id": "hybrid_fusion",
            "display_name": model_cfg["hybrid_fusion"]["display_name"],
            "feature_input": "Late fusion: P(tabular_full) + P(DistilBERT)",
            "key_hyperparameters": f"meta_learner={model_cfg['hybrid_fusion']['meta_learner']}",
            "seed": model_cfg["seed"],
        },
    ]
    return pd.DataFrame(rows)


def build_cross_generator_table() -> pd.DataFrame:
    rows = []
    for regime, pairs in [
        ("E1_in_generator", [("human", "human"), ("llama", "llama"), ("mistral", "mistral"), ("qwen", "qwen")]),
        ("E2_LOGO", [("human+mistral+qwen", "llama"), ("human+llama+qwen", "mistral"), ("human+llama+mistral", "qwen")]),
    ]:
        for train_g, test_g in pairs:
            rows.append(
                {
                    "regime": regime,
                    "train_generators": train_g,
                    "test_generator": test_g,
                    "model": "hybrid_late_fusion (planned across all models)",
                    "fpr_at_95_recall": TBD,
                    "fpr_at_default_0_5": TBD,
                    "precision": TBD,
                    "recall": TBD,
                    "f1": TBD,
                    "f1_ci_95": TBD,
                    "auc": TBD,
                    "balanced_accuracy": TBD,
                    "cross_generator_f1_drop_pp": TBD,
                }
            )
    return pd.DataFrame(rows)


def build_recalibration_table() -> pd.DataFrame:
    rows = []
    for gen in ("llama", "mistral", "qwen"):
        rows.append(
            {
                "held_out_generator": gen,
                "calibration_slice_pct": "20% (disjoint from test)",
                "default_thr_0_5_f1": TBD,
                "default_thr_0_5_fpr": TBD,
                "recal_max_f1_thr": TBD,
                "recal_max_f1": TBD,
                "recal_max_f1_fpr": TBD,
                "recal_fpr_le_1pct_thr": TBD,
                "recal_fpr_le_1pct_recall": TBD,
                "recal_fpr_le_1pct_fpr": TBD,
                "calibration_gap_reduction_pct": TBD,
            }
        )
    return pd.DataFrame(rows)


def build_paraphrase_attack_table() -> pd.DataFrame:
    rows = []
    for model_name in ("Baseline A (TF-IDF+LR)", "Baseline B (TF-IDF+LinearSVM)", "Style-Only", "DistilBERT", "Hybrid Late Fusion"):
        rows.append(
            {
                "detector": model_name,
                "paraphrase_model": "qwen2.5:7b (local)",
                "tested_phishing_emails": TBD,
                "detected_original": TBD,
                "detected_paraphrased": TBD,
                "evasion_rate": TBD,
                "post_attack_recall": TBD,
                "refusals_recorded": TBD,
            }
        )
    return pd.DataFrame(rows)


def build_shortcut_checks_table() -> pd.DataFrame:
    rows = [
        {
            "check_name": "E5.1 Length-only baseline (phishing vs legitimate)",
            "input_feature": "token_length only",
            "auc": TBD,
            "f1": TBD,
            "fpr_at_default": TBD,
            "shortcut_risk_flag": TBD,
            "mitigation": "Quantile length matching within 80-250 whitespace tokens",
        },
        {
            "check_name": "E5.2 Author classification on legitimate-only emails (human vs LLM)",
            "input_feature": "TF-IDF on legitimate emails only",
            "auc": TBD,
            "f1": TBD,
            "fpr_at_default": TBD,
            "shortcut_risk_flag": TBD,
            "mitigation": "Strip source tokens (Enron, 2001, headers) and inspect top weights",
        },
        {
            "check_name": "E5.3 Metadata-only baseline audit",
            "input_feature": "headers, dates, sender, source (disallowed in deployment)",
            "auc": TBD,
            "f1": TBD,
            "fpr_at_default": TBD,
            "shortcut_risk_flag": TBD,
            "mitigation": "Strict exclusion of metadata columns from feature pipeline",
        },
    ]
    return pd.DataFrame(rows)


def build_comparison_table() -> pd.DataFrame:
    rows = [
        {"dimension": "Task", "base_paper_gutierrez_2026": "Human phishing vs LLM phishing", "proposed_project": "Phishing vs legitimate (both human and LLM)"},
        {"dimension": "Legitimate emails", "base_paper_gutierrez_2026": "Absent (phishing-only corpus)", "proposed_project": "Included, human and LLM"},
        {"dimension": "LLMs", "base_paper_gutierrez_2026": "GPT-4.1, DeepSeek 3.2, Llama 3.3 70B (paid/API)", "proposed_project": "Llama, Mistral, Qwen (free/local via Ollama)"},
        {"dimension": "Length control", "base_paper_gutierrez_2026": "Not controlled", "proposed_project": "Length-controlled (80-250 tokens, quantile matching)"},
        {"dimension": "Features", "base_paper_gutierrez_2026": "17 stylometric features", "proposed_project": "TF-IDF (word + char), 13 style, 6 URL features"},
        {"dimension": "Models", "base_paper_gutierrez_2026": "Logistic Regression, XGBoost", "proposed_project": "TF-IDF+LR/SVM, Style-Only, DistilBERT, Hybrid Late Fusion"},
        {"dimension": "Attack test", "base_paper_gutierrez_2026": "Absent (listed as future work)", "proposed_project": "LLM paraphrase attack + evasion rate"},
        {"dimension": "Main metric", "base_paper_gutierrez_2026": "F1 and AUC", "proposed_project": "FPR primary (FPR@95% recall, FPR@0.5), plus F1/AUC"},
        {"dimension": "Demo", "base_paper_gutierrez_2026": "None", "proposed_project": "Interactive Streamlit demo with feature attribution"},
        {"dimension": "Positioning", "base_paper_gutierrez_2026": "Cross-model phishing generator evaluation", "proposed_project": "Systematic extension (not claimed as 'first' or 'novel')"},
    ]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CSV tables in reports/tables/.")
    parser.add_argument("--model-config", default="configs/models.yaml")
    parser.add_argument("--exp-config", default="configs/experiments.yaml")
    args = parser.parse_args()

    model_cfg = load_yaml(args.model_config)
    exp_cfg = load_yaml(args.exp_config)
    logger = get_logger("12_tables", "reports/logs/12_make_tables_figures.log")

    root = project_root()
    tables_dir = root / exp_cfg["outputs"]["tables_dir"]
    logs_dir = root / exp_cfg["outputs"]["logs_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Verify whether non-smoke experiment logs exist
    real_cross = _has_real_run_log(logs_dir, "08_cross_generator_results.json")
    if real_cross is None:
        logger.info("No real (non-smoke) experiment logs found; writing TBD_AFTER_RUN in all result cells.")

    tables = {
        "dataset_summary.csv": build_dataset_summary_table(),
        "feature_groups.csv": build_feature_groups_table(),
        "model_configs.csv": build_model_configs_table(model_cfg),
        "cross_generator_matrix.csv": build_cross_generator_table(),
        "threshold_recalibration.csv": build_recalibration_table(),
        "paraphrase_attack.csv": build_paraphrase_attack_table(),
        "shortcut_checks.csv": build_shortcut_checks_table(),
        "comparison_with_base_paper.csv": build_comparison_table(),
    }

    for fname, df in tables.items():
        out_path = tables_dir / fname
        df.to_csv(out_path, index=False)
        logger.info("Wrote %s (%d rows)", out_path, len(df))


if __name__ == "__main__":
    main()
