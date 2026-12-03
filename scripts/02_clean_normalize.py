"""Script 02: Clean, normalize, defang URLs, and merge human + LLM email corpora."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.cleaning import build_combined_text, clean_email_fields, count_whitespace_tokens
from phishing_detector.data import validate_schema
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and normalize human + LLM corpora.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    logger = get_logger("02_clean_normalize", "reports/logs/02_clean_normalize.log")
    root = project_root()

    frames: list[pd.DataFrame] = []
    for key in ("human_registered_csv", "llm_generated_csv"):
        p = root / cfg["paths"][key]
        if p.exists():
            frames.append(pd.read_csv(p))
            logger.info("Loaded %d rows from %s", len(frames[-1]), p)

    if not frames:
        logger.error("No input datasets found. Run scripts/00_download_and_register_data.py first.")
        sys.exit(1)

    df = pd.concat(frames, ignore_index=True)
    leak_tokens = cfg.get("cleaning", {}).get("leak_tokens_to_strip", [])

    cleaned_subjects: list[str] = []
    cleaned_bodies: list[str] = []
    combined_texts: list[str] = []
    token_lengths: list[int] = []

    for _, row in df.iterrows():
        subj_c, body_c = clean_email_fields(
            str(row.get("subject", "") or ""),
            str(row.get("body", "") or ""),
            leak_tokens=leak_tokens,
        )
        txt = build_combined_text(subj_c, body_c)
        cleaned_subjects.append(subj_c)
        cleaned_bodies.append(body_c)
        combined_texts.append(txt)
        token_lengths.append(count_whitespace_tokens(txt))

    df["subject"] = cleaned_subjects
    df["body"] = cleaned_bodies
    df["text"] = combined_texts
    df["token_length"] = token_lengths

    before_dedup = len(df)
    df = df[df["body"].str.strip().astype(bool)].copy()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df = validate_schema(df)

    out_csv = root / cfg["paths"]["cleaned_all_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Cleaned dataset: %d -> %d rows saved to %s", before_dedup, len(df), out_csv)

    save_json(
        {
            "input_rows": before_dedup,
            "output_rows": int(len(df)),
            "by_label": df["label"].value_counts().to_dict(),
            "by_generator": df["generator"].value_counts().to_dict(),
        },
        "reports/logs/02_clean_summary.json",
    )


if __name__ == "__main__":
    main()
