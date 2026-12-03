"""Script 03: Perform length-controlled quantile matching and build stratified + LOGO splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.data import (
    assign_stratified_splits,
    build_logo_splits,
    length_controlled_match,
    validate_schema,
)
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Build length-controlled splits and LOGO folds.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--exp-config", default="configs/experiments.yaml")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    exp_cfg = load_yaml(args.exp_config)
    seed = int(data_cfg.get("seed", 42))
    set_seed(seed)
    logger = get_logger("03_splits", "reports/logs/03_build_length_controlled_splits.log")

    root = project_root()
    in_csv = root / data_cfg["paths"]["cleaned_all_csv"]
    if not in_csv.exists():
        logger.error("Missing %s. Run scripts/02_clean_normalize.py first.", in_csv)
        sys.exit(1)

    df = validate_schema(pd.read_csv(in_csv))
    lc_cfg = data_cfg["length_control"]
    matched_df, stats = length_controlled_match(
        df,
        min_tokens=int(lc_cfg["min_tokens"]),
        max_tokens=int(lc_cfg["max_tokens"]),
        num_bins=int(lc_cfg["num_quantile_bins"]),
        seed=seed,
    )
    if matched_df.empty:
        logger.warning("No rows fell in [%d, %d] tokens; keeping cleaned rows for smoke compatibility.", lc_cfg["min_tokens"], lc_cfg["max_tokens"])
        matched_df = df.copy()

    sp_cfg = data_cfg["splits"]
    in_gen_df = assign_stratified_splits(
        matched_df,
        train_ratio=float(sp_cfg["train_ratio"]),
        val_ratio=float(sp_cfg["val_ratio"]),
        test_ratio=float(sp_cfg["test_ratio"]),
        seed=seed,
    )
    in_gen_df = validate_schema(in_gen_df, allow_unassigned_split=False)

    lc_out = root / data_cfg["paths"]["length_controlled_csv"]
    in_gen_df.to_csv(lc_out, index=False)

    splits_dir = root / data_cfg["paths"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)
    in_gen_df.to_csv(splits_dir / "in_generator_splits.csv", index=False)

    cal_frac = float(sp_cfg["calibration_fraction_of_heldout"])
    logo_summary: dict[str, dict[str, int]] = {}
    for held_out in exp_cfg["experiments"]["E2_leave_one_generator_out"]["held_out_llm_generators"]:
        if (in_gen_df["generator"] == held_out).sum() == 0:
            logger.warning("Generator '%s' has 0 rows; skipping LOGO file.", held_out)
            continue
        logo_df = build_logo_splits(
            in_gen_df,
            held_out_generator=held_out,
            calibration_fraction=cal_frac,
            val_fraction=float(sp_cfg["val_ratio"]),
            seed=seed,
        )
        logo_path = splits_dir / f"logo_{held_out}.csv"
        logo_df.to_csv(logo_path, index=False)
        logo_summary[held_out] = logo_df["split"].value_counts().to_dict()
        logger.info("Saved LOGO split for held-out '%s': %s", held_out, logo_summary[held_out])

    save_json(
        {
            "length_control_stats": stats,
            "in_generator_splits": in_gen_df["split"].value_counts().to_dict(),
            "logo_splits": logo_summary,
        },
        "reports/logs/03_split_summary.json",
    )


if __name__ == "__main__":
    main()
