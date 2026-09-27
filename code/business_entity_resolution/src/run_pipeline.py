"""Command-line entry point for the staged entity-resolution pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from .stage_0 import Stage0Error, run_stage_0
from .stage_1 import Stage1Error, run_stage_1
from .stage_2 import Stage2Error, run_stage_2
from .stage_3 import Stage3Error, run_stage_3


def _load_config(path: Path) -> tuple[dict[str, Any], Path]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    root = (path.parent / config.get("project_root", ".")).resolve()
    return config, root


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test", "all"), required=True)
    parser.add_argument(
        "--stages",
        default="0",
        help="Comma-separated stage numbers. Implemented: 0,1,2,3.",
    )
    parser.add_argument("--force", action="store_true", help="Replace existing artifacts")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    stages = {item.strip() for item in args.stages.split(",") if item.strip()}
    unsupported = stages - {"0", "1", "2", "3"}
    if unsupported:
        raise SystemExit(f"Stages not implemented yet: {', '.join(sorted(unsupported))}")
    config, root = _load_config(args.config.resolve())
    dataset_dir = root / config["data"]["dataset_dir"]
    interim_dir = root / config["data"]["interim_dir"]
    candidates_dir = root / config["data"]["candidates_dir"]
    features_dir = root / config["data"]["features_dir"]
    splits = ("train", "test") if args.split == "all" else (args.split,)
    for split in splits:
        if "0" in stages:
            report = run_stage_0(
                split=split,
                dataset_dir=dataset_dir,
                interim_dir=interim_dir,
                settings=config["stage_0"],
                force=args.force,
            )
            print(json.dumps({
                "stage": 0,
                "split": split,
                "status": report["status"],
                "rows": {key: value["rows"] for key, value in report["sources"].items()},
                "countries": report["countries"],
                "ground_truth": report.get("ground_truth"),
            }, indent=2))
        if "1" in stages:
            report = run_stage_1(
                split=split,
                dataset_dir=dataset_dir,
                interim_dir=interim_dir,
                settings=config["stage_1"],
                force=args.force,
            )
            print(json.dumps({
                "stage": 1,
                "split": split,
                "status": report["status"],
                "rows": report["rows"],
                "rows_by_source": report["rows_by_source"],
                "token_dictionary": report["token_dictionary"],
            }, indent=2, ensure_ascii=False))
        if "2" in stages:
            report = run_stage_2(
                split=split,
                dataset_dir=dataset_dir,
                interim_dir=interim_dir,
                candidates_dir=candidates_dir,
                settings=config["stage_2"],
                force=args.force,
            )
            print(json.dumps({
                "stage": 2,
                "split": split,
                "status": report["status"],
                "acceptance_passed": report["acceptance_passed"],
                "metrics": report["metrics"],
                "output": report["output"],
            }, indent=2))
        if "3" in stages:
            report = run_stage_3(
                split=split,
                dataset_dir=dataset_dir,
                interim_dir=interim_dir,
                candidates_dir=candidates_dir,
                features_dir=features_dir,
                settings=config["stage_3"],
                force=args.force,
            )
            print(json.dumps({
                "stage": 3,
                "split": split,
                "status": report["status"],
                "pairs": report["pairs"],
                "features": report["features"],
                "positive_rate": report["positive_rate"],
                "output": report["output"],
            }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Stage0Error, Stage1Error, Stage2Error, Stage3Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
