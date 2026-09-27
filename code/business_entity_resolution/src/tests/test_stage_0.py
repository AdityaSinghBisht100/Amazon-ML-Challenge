from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.stage_0 import Stage0Error, run_stage_0


SETTINGS = {
    "batch_size_bytes": 1024,
    "parquet_row_group_size": 2,
    "parquet_compression": "zstd",
    "parquet_compression_level": 3,
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _valid_train(root: Path) -> tuple[Path, Path]:
    train = root / "dataset" / "train"
    header = "entity_id\tbusiness_name\tbusiness_address\tcountry\n"
    _write(train / "train_source1.tsv", header + "S1-1\tAcme\t1 Road\tUS\nS1-2\tराम\t\tIndia\n")
    _write(train / "train_source2.tsv", header + "S2-1\tAcme Inc\t1 Rd\tUS\n")
    _write(train / "train_source3.tsv", header + "S3-1\tराम लिमिटेड\tDelhi\tIndia\n")
    _write(
        train / "train_ground_truth.tsv",
        "source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1\nS1-2\tS3-1\n",
    )
    return root / "dataset", root / "interim"


def test_stage_0_writes_contract_and_report(tmp_path: Path) -> None:
    dataset, interim = _valid_train(tmp_path)
    report = run_stage_0(
        split="train",
        dataset_dir=dataset,
        interim_dir=interim,
        settings=SETTINGS,
    )
    assert report["status"] == "passed"
    assert report["ground_truth"]["links"] == 2
    assert report["ground_truth"]["cross_country_links"] == 0
    assert report["sources"]["S1"]["profile_by_country"]["India"]["empty_addresses"] == 1
    table = pq.read_table(interim / "train_s1.parquet")
    assert table.column_names == ["entity_id", "source", "name_raw", "addr_raw", "country"]
    assert table["source"].to_pylist() == ["S1", "S1"]
    disk_report = json.loads((interim / "stage_0_train_report.json").read_text("utf-8"))
    assert disk_report["config_hash"] == report["config_hash"]


def test_duplicate_source_id_fails(tmp_path: Path) -> None:
    dataset, interim = _valid_train(tmp_path)
    source2 = dataset / "train" / "train_source2.tsv"
    source2.write_text(source2.read_text("utf-8") + "S2-1\tOther\t2 Road\tUS\n", "utf-8")
    with pytest.raises(Stage0Error, match="duplicate entity_id"):
        run_stage_0(
            split="train", dataset_dir=dataset, interim_dir=interim, settings=SETTINGS
        )


def test_ground_truth_one_owner_violation_fails(tmp_path: Path) -> None:
    dataset, interim = _valid_train(tmp_path)
    gt = dataset / "train" / "train_ground_truth.tsv"
    _write(
        gt,
        "source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1\nS1-2\tS2-1,S3-1\n",
    )
    with pytest.raises(Stage0Error, match="one-owner"):
        run_stage_0(
            split="train", dataset_dir=dataset, interim_dir=interim, settings=SETTINGS
        )


def test_cross_country_links_are_reported(tmp_path: Path) -> None:
    dataset, interim = _valid_train(tmp_path)
    gt = dataset / "train" / "train_ground_truth.tsv"
    _write(
        gt,
        "source1_entity_id\tmatched_entity_ids\nS1-1\t\nS1-2\tS2-1,S3-1\n",
    )
    report = run_stage_0(
        split="train", dataset_dir=dataset, interim_dir=interim, settings=SETTINGS
    )
    assert report["ground_truth"]["cross_country_links"] == 1
    assert report["ground_truth"]["country_partition_safe"] is False
