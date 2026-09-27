from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.stage_1.address import parse_address
from src.stage_1.schema import NORM_SCHEMA
from src.stage_1.text import enrich_name
from src.stage_3 import Stage3Error, run_stage_3
from src.stage_3.features import FEATURE_NAMES


SETTINGS = {
    "batch_rows": 2,
    "workers": 1,
    "max_pending_batches": 2,
    "progress_interval_seconds": 0,
    "parquet_row_group_size": 2,
    "parquet_compression": "zstd",
    "parquet_compression_level": 3,
    "rare_token_idf_threshold": 2.0,
    "duckdb_memory_limit": "1GB",
    "duckdb_threads": 2,
}


def _record(entity_id: str, source: str, name: str, address: str, country: str) -> dict:
    return {
        "entity_id": entity_id,
        "source": source,
        "name_raw": name,
        "addr_raw": address,
        "country": country,
        **enrich_name(name, {}),
        **parse_address(address, country),
    }


def _workspace(root: Path, duplicate: bool = False) -> tuple[Path, Path, Path, Path]:
    dataset, interim = root / "dataset", root / "interim"
    candidates, features = root / "candidates", root / "features"
    interim.mkdir()
    candidates.mkdir()
    train = dataset / "train"
    train.mkdir(parents=True)
    records = [
        _record("S1-1", "S1", "Acme Corporation", "1 Main St, Austin, TX 78701", "US"),
        _record("S1-2", "S1", "Beta LLC", "2 Oak Rd, Dallas, TX 75001", "US"),
        _record("S2-1", "S2", "ACME CORP", "1 Main Street, Austin, TX 78701", "US"),
        _record("S2-2", "S2", "Noise Inc", "99 Elsewhere, Miami, FL", "US"),
        _record("S3-1", "S3", "Beta L.L.C.", "2 Oak Road, Dallas, TX 75001", "US"),
    ]
    pq.write_table(pa.Table.from_pylist(records, schema=NORM_SCHEMA), interim / "train_norm.parquet")
    (interim / "stage_1_train_report.json").write_text(
        json.dumps({"status": "passed", "config_hash": "stage1-test"}), "utf-8"
    )
    (train / "train_ground_truth.tsv").write_text(
        "source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1\nS1-2\tS3-1\n", "utf-8"
    )
    pair_rows = [
        {"s1_id": "S1-1", "cand_id": "S2-1", "blocker_mask": 3, "tfidf_score": 0.95, "ann_cos": 0.91, "ann_rank": 1},
        {"s1_id": "S1-2", "cand_id": "S2-1", "blocker_mask": 4, "tfidf_score": 0.20, "ann_cos": 0.40, "ann_rank": 2},
        {"s1_id": "S1-2", "cand_id": "S3-1", "blocker_mask": 15, "tfidf_score": 0.94, "ann_cos": 0.90, "ann_rank": 1},
    ]
    if duplicate:
        pair_rows.append(pair_rows[0])
    pq.write_table(pa.Table.from_pylist(pair_rows), candidates / "train_pairs.parquet")
    return dataset, interim, candidates, features


def test_stage_3_end_to_end(tmp_path: Path) -> None:
    dataset, interim, candidates, features = _workspace(tmp_path)
    report = run_stage_3(
        split="train", dataset_dir=dataset, interim_dir=interim,
        candidates_dir=candidates, features_dir=features, settings=SETTINGS,
    )
    assert report["status"] == "passed"
    assert report["pairs"] == 3
    assert report["positive_pairs"] == 2
    assert report["features"] == 176
    table = pq.read_table(features / "train_feat.parquet")
    assert table.num_rows == 3
    assert len(table.column_names) == 2 + len(FEATURE_NAMES) + 1
    assert sorted(table["label"].to_pylist()) == [0, 1, 1]
    assert table["candidate_owner_margin"].to_pylist()[0] > 0


def test_stage_3_rejects_duplicate_pairs(tmp_path: Path) -> None:
    dataset, interim, candidates, features = _workspace(tmp_path, duplicate=True)
    with pytest.raises(Stage3Error, match="duplicate Stage 2 pair"):
        run_stage_3(
            split="train", dataset_dir=dataset, interim_dir=interim,
            candidates_dir=candidates, features_dir=features, settings=SETTINGS,
        )
