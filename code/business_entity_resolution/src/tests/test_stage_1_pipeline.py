from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from src.stage_0 import run_stage_0
from src.stage_1 import run_stage_1


STAGE0 = {
    "batch_size_bytes": 1024,
    "parquet_row_group_size": 2,
    "parquet_compression": "zstd",
    "parquet_compression_level": 3,
}
STAGE1 = {
    "batch_rows": 2,
    "workers": 1,
    "max_pending_batches": 2,
    "progress_interval_seconds": 0,
    "parquet_row_group_size": 2,
    "parquet_compression": "zstd",
    "parquet_compression_level": 3,
    "token_dictionary_min_count": 1,
    "token_dictionary_min_confidence": 0.5,
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, "utf-8")


def test_stage_1_full_contract(tmp_path: Path) -> None:
    train = tmp_path / "dataset" / "train"
    header = "entity_id\tbusiness_name\tbusiness_address\tcountry\n"
    _write(train / "train_source1.tsv", header + "S1-1\tRam Marketing Private Limited\t10 Main Road, Delhi, DL 110001\tIndia\n")
    _write(train / "train_source2.tsv", header + "S2-1\tराम मार्केटिंग प्राइवेट लिमिटेड\t10 Main Rd, Delhi, DL 110001\tIndia\n")
    _write(train / "train_source3.tsv", header + "S3-1\tRAM-MARKETING.IN\t10 Main Road, Delhi\tIndia\n")
    _write(train / "train_ground_truth.tsv", "source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1,S3-1\n")
    dataset = tmp_path / "dataset"
    interim = tmp_path / "interim"
    run_stage_0(split="train", dataset_dir=dataset, interim_dir=interim, settings=STAGE0)
    report = run_stage_1(
        split="train", dataset_dir=dataset, interim_dir=interim, settings=STAGE1
    )
    assert report["status"] == "passed"
    assert report["rows"] == 3
    assert report["token_dictionary"]["accepted_tokens"] >= 2
    table = pq.read_table(interim / "train_norm.parquet")
    assert table.num_rows == 3
    assert table["name_translit"].to_pylist()[1].startswith("ram marketing")
    assert table["state_std"].to_pylist()[:2] == ["delhi", "delhi"]
    assert table["domain_tokens"].to_pylist()[2] == ["ram", "marketing"]
    disk = json.loads((interim / "stage_1_train_report.json").read_text("utf-8"))
    assert disk["config_hash"] == report["config_hash"]
