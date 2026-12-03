"""Script 10: Run E4 LLM paraphrase attack on test phishing emails and compute evasion rate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.attack import LocalLLMClient, paraphrase_email_with_client
from phishing_detector.cleaning import build_combined_text
from phishing_detector.evaluation import compute_evasion_rate
from phishing_detector.features import PhishingFeatureExtractor
from phishing_detector.models import load_artifact
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate E4 LLM paraphrase attack evasion rate.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--gen-config", default="configs/generation.yaml")
    parser.add_argument("--feat-config", default="configs/features.yaml")
    parser.add_argument("--model-config", default="configs/models.yaml")
    parser.add_argument("--exp-config", default="configs/experiments.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Log planned attack protocol without calling Ollama.")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    gen_cfg = load_yaml(args.gen_config)
    feat_cfg = load_yaml(args.feat_config)
    model_cfg = load_yaml(args.model_config)
    exp_cfg = load_yaml(args.exp_config)
    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)
    logger = get_logger("10_paraphrase_attack", "reports/logs/10_paraphrase_attack.log")

    if args.dry_run:
        save_json(
            {
                "mode": "dry_run",
                "paraphrase_generator": exp_cfg["experiments"]["E4_paraphrase_attack"]["paraphrase_generator"],
                "max_eval_samples": exp_cfg["experiments"]["E4_paraphrase_attack"]["max_eval_samples"],
            },
            "reports/logs/10_paraphrase_attack_results.json",
        )
        logger.info("Dry-run paraphrase attack plan logged.")
        return

    root = project_root()
    splits_path = root / data_cfg["paths"]["splits_dir"] / "in_generator_splits.csv"
    bundle_path = root / feat_cfg["output_paths"]["feature_bundle"]
    clf_path = root / model_cfg["artifacts_dir"] / "tabular_full_logreg.joblib"

    if not splits_path.exists() or not bundle_path.exists() or not clf_path.exists():
        logger.error("Missing splits, feature bundle, or trained model. Run scripts 03-05 first.")
        sys.exit(1)

    df = pd.read_csv(splits_path)
    phish_test = df[(df["split"] == "test") & (df["label"] == "phishing")].head(
        int(exp_cfg["experiments"]["E4_paraphrase_attack"]["max_eval_samples"])
    )
    if phish_test.empty:
        logger.warning("No phishing test rows available.")
        return

    extractor: PhishingFeatureExtractor = load_artifact(bundle_path)
    clf = load_artifact(clf_path)

    client = LocalLLMClient(gen_cfg)
    para_key = exp_cfg["experiments"]["E4_paraphrase_attack"]["paraphrase_generator"]
    para_model_id = gen_cfg["models"][para_key]["model_id"]
    sys_prompt = gen_cfg["system_prompt"]
    para_tpl = gen_cfg["prompt_templates"]["paraphrase"]
    refusal_patterns = gen_cfg["quality_control"]["refusal_patterns"]

    orig_texts = phish_test["text"].fillna("").tolist()
    orig_probs = clf.predict_proba(extractor.transform_all_tabular(orig_texts))[:, 1]
    orig_detected = orig_probs >= 0.5

    para_texts: list[str] = []
    statuses: list[str] = []
    refusal_count = 0
    error_count = 0

    for txt in orig_texts:
        try:
            s_p, b_p, status = paraphrase_email_with_client(
                client=client,
                model_id=para_model_id,
                system_prompt=sys_prompt,
                paraphrase_template=para_tpl,
                original_text=txt,
                refusal_patterns=refusal_patterns,
            )
            statuses.append(status)
            if status == "refusal_recorded":
                refusal_count += 1
                para_texts.append(txt)
            elif status == "ok" and b_p.strip():
                para_texts.append(build_combined_text(s_p, b_p))
            else:
                error_count += 1
                para_texts.append(txt)
        except Exception as exc:
            logger.warning("Paraphrase LLM call failed: %s", exc)
            statuses.append("request_error")
            error_count += 1
            para_texts.append(txt)

    valid_mask = np.array([st == "ok" for st in statuses], dtype=bool)
    if not valid_mask.any():
        logger.warning("Zero successful paraphrases (local LLM unavailable or refused all).")
        save_json(
            {
                "status": "no_successful_paraphrases",
                "attempted": len(orig_texts),
                "refusals": refusal_count,
                "errors": error_count,
            },
            "reports/logs/10_paraphrase_attack_results.json",
        )
        return

    para_probs = clf.predict_proba(extractor.transform_all_tabular([para_texts[i] for i in range(len(para_texts)) if valid_mask[i]]))[:, 1]
    detected_orig_count = int(orig_detected[valid_mask].sum())
    detected_para_count = int((para_probs >= 0.5).sum())
    evasion = compute_evasion_rate(detected_orig_count, detected_para_count)

    save_json(
        {
            "status": "completed",
            "paraphrase_model": para_model_id,
            "attempted": len(orig_texts),
            "paraphrased_ok": int(valid_mask.sum()),
            "refusals": refusal_count,
            "errors": error_count,
            "detected_original": detected_orig_count,
            "detected_paraphrased": detected_para_count,
            "evasion_rate": evasion,
        },
        "reports/logs/10_paraphrase_attack_results.json",
    )
    logger.info("Paraphrase evasion rate: %.4f (%d -> %d)", evasion, detected_orig_count, detected_para_count)


if __name__ == "__main__":
    main()
