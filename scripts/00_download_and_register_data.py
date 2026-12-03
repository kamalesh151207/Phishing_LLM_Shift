"""Script 00: Register public human phishing/legitimate datasets or build a SMOKE_TEST_ONLY fixture."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.data import build_smoke_test_fixture, load_local_public_corpus, validate_schema
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Register raw human email corpora into unified schema.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Generate synthetic 20-email SMOKE_TEST_ONLY fixture when public datasets are unavailable.",
    )
    parser.add_argument("--max-per-source", type=int, default=2500, help="Max records per raw source.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    logger = get_logger("00_register_data", "reports/logs/00_download_and_register_data.log")

    root = project_root()
    out_csv = root / cfg["paths"]["human_registered_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        per_class = int(cfg["splits"].get("smoke_test_per_class", 10))
        df = build_smoke_test_fixture(per_class=per_class, seed=seed)
        df.to_csv(out_csv, index=False)
        logger.warning(
            "Created SMOKE_TEST_ONLY fixture (%d rows) at %s. Do NOT report smoke-test metrics.",
            len(df),
            out_csv,
        )
        save_json({"mode": "SMOKE_TEST_ONLY", "rows": len(df), "output": str(out_csv)}, "reports/logs/00_register_summary.json")
        return

    all_records: list[dict[str, object]] = []
    source_counts: dict[str, int] = {}
    for label in ("phishing", "legitimate"):
        for src in cfg.get("human_sources", {}).get(label, []):
            src_name = src["name"]
            src_dir = root / src["path"]
            recs = load_local_public_corpus(
                source_name=src_name,
                source_dir=src_dir,
                label=label,
                max_records=args.max_per_source,
            )
            source_counts[src_name] = len(recs)
            all_records.extend(recs)
            logger.info("Source %-16s (%s): loaded %d records from %s", src_name, label, len(recs), src_dir)

    if not all_records:
        logger.error(
            "No raw datasets found under data/raw/. See data/raw/README.md for download instructions, "
            "or run with --smoke-test for an offline 20-email SMOKE_TEST_ONLY pipeline check."
        )
        save_json(
            {"mode": "no_raw_data", "source_counts": source_counts, "rows": 0},
            "reports/logs/00_register_summary.json",
        )
        sys.exit(1)

    df = validate_schema(pd.DataFrame(all_records))
    df.to_csv(out_csv, index=False)
    logger.info("Saved %d registered human records to %s", len(df), out_csv)
    save_json(
        {"mode": "public_corpora", "source_counts": source_counts, "rows": len(df), "output": str(out_csv)},
        "reports/logs/00_register_summary.json",
    )


if __name__ == "__main__":
    main()
