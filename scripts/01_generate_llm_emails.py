"""Script 01: Generate synthetic phishing and legitimate emails with local open-weight LLMs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.attack import LocalLLMClient, parse_subject_and_body, passes_generation_qc
from phishing_detector.cleaning import build_combined_text, clean_email_fields, count_whitespace_tokens
from phishing_detector.data import validate_schema
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate phishing and legitimate emails via local LLMs.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--gen-config", default="configs/generation.yaml")
    parser.add_argument("--models", nargs="+", default=["llama", "mistral", "qwen"])
    parser.add_argument("--per-cell", type=int, default=None, help="Override emails per (model, class, theme).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not call Ollama/local LLM; log planned generation matrix and exit cleanly.",
    )
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    gen_cfg = load_yaml(args.gen_config)
    seed = int(gen_cfg.get("seed", 42))
    set_seed(seed)
    logger = get_logger("01_generate_llm", "reports/logs/01_generate_llm_emails.log")

    root = project_root()
    themes = gen_cfg["themes"]
    per_cell = args.per_cell or int(gen_cfg["targets"]["emails_per_class_per_theme_per_model"])

    if args.dry_run:
        plan = {
            "mode": "dry_run",
            "models": args.models,
            "themes": themes,
            "classes": ["phishing", "legitimate"],
            "per_cell": per_cell,
            "total_planned": len(args.models) * len(themes) * 2 * per_cell,
        }
        save_json(plan, gen_cfg["quality_control"]["qc_log_path"])
        logger.info("Dry-run plan logged: %s", plan)
        return

    client = LocalLLMClient(gen_cfg)
    system_prompt = gen_cfg["system_prompt"]
    templates = gen_cfg["prompt_templates"]
    qc_cfg = gen_cfg["quality_control"]
    refusal_patterns = qc_cfg["refusal_patterns"]

    qc_counts: dict[str, int] = {
        "attempted": 0,
        "accepted": 0,
        "refusal_detected": 0,
        "empty_subject": 0,
        "empty_body": 0,
        "length_out_of_range": 0,
        "near_duplicate": 0,
        "request_error": 0,
    }
    accepted_rows: list[dict[str, object]] = []
    accepted_texts: list[str] = []

    raw_jsonl_path = root / qc_cfg["raw_generations_path"]
    raw_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    with raw_jsonl_path.open("w", encoding="utf-8") as raw_fh:
        for gen_key in args.models:
            model_info = gen_cfg["models"][gen_key]
            model_id = model_info["model_id"]
            for label in ("phishing", "legitimate"):
                for theme in themes:
                    collected = 0
                    attempts = 0
                    max_attempts = per_cell * 3
                    while collected < per_cell and attempts < max_attempts:
                        attempts += 1
                        qc_counts["attempted"] += 1
                        prompt = templates[label].format(theme=theme.replace("_", " "))
                        try:
                            raw_output = client.generate(
                                model_id=model_id,
                                system_prompt=system_prompt,
                                user_prompt=prompt,
                            )
                        except Exception as exc:
                            qc_counts["request_error"] += 1
                            logger.warning("Local LLM request failed (%s / %s / %s): %s", gen_key, label, theme, exc)
                            raw_fh.write(
                                json.dumps(
                                    {"generator": gen_key, "label": label, "theme": theme, "status": "request_error", "error": str(exc)}
                                )
                                + "\n"
                            )
                            break

                        subj, body = parse_subject_and_body(raw_output)
                        passed, reason = passes_generation_qc(
                            subject=subj,
                            body=body,
                            raw_text=raw_output,
                            existing_texts=accepted_texts,
                            min_words=int(qc_cfg["min_words"]),
                            max_words=int(qc_cfg["max_words"]),
                            jaccard_threshold=float(qc_cfg["near_duplicate_jaccard_threshold"]),
                            refusal_patterns=refusal_patterns,
                        )

                        raw_fh.write(
                            json.dumps(
                                {
                                    "generator": gen_key,
                                    "model_id": model_id,
                                    "label": label,
                                    "theme": theme,
                                    "status": reason,
                                    "raw_output": raw_output,
                                }
                            )
                            + "\n"
                        )

                        if not passed:
                            qc_counts[reason] = qc_counts.get(reason, 0) + 1
                            if reason == "refusal_detected":
                                # Record refusal transparently; do not attempt safety bypass.
                                logger.info("Recorded refusal from %s on (%s, %s).", gen_key, label, theme)
                            continue

                        subj_c, body_c = clean_email_fields(subj, body)
                        text = build_combined_text(subj_c, body_c)
                        accepted_texts.append(text)
                        collected += 1
                        qc_counts["accepted"] += 1
                        accepted_rows.append(
                            {
                                "email_id": f"llm_{gen_key}_{label}_{theme}_{collected:04d}",
                                "subject": subj_c,
                                "body": body_c,
                                "text": text,
                                "label": label,
                                "author_type": "llm",
                                "generator": gen_key,
                                "theme": theme,
                                "source": f"local_{gen_key}",
                                "token_length": count_whitespace_tokens(text),
                                "split": "unassigned",
                                "notes": f"model_id:{model_id}",
                            }
                        )

    out_csv = root / data_cfg["paths"]["llm_generated_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if accepted_rows:
        df = validate_schema(pd.DataFrame(accepted_rows))
        df.to_csv(out_csv, index=False)
        logger.info("Saved %d QC-passed LLM emails to %s", len(df), out_csv)
    else:
        logger.warning("Zero LLM emails generated (check local Ollama server). QC log saved.")

    save_json(qc_counts, qc_cfg["qc_log_path"])


if __name__ == "__main__":
    main()
