from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.stage_1.address import parse_address
from src.stage_1.schema import NORM_SCHEMA
from src.stage_1.text import enrich_name
from src.stage_2 import run_stage_2
from src.stage_3 import run_stage_3


SETTINGS = {
    "batch_rows": 2,
    "progress_interval_seconds": 0,
    "max_candidates_per_s1": 3,
    "exact_max_block_size": 10,
    "parquet_compression": "zstd",
    "parquet_compression_level": 3,
    "duckdb_memory_limit": "1GB",
    "duckdb_threads": 2,
    "enforce_acceptance": True,
    "acceptance_pair_completeness": 1.0,
    "acceptance_country_completeness": 1.0,
    "tfidf": {
        "enabled": True,
        "max_features": 1000,
        "min_df": 1,
        "max_df": 1.0,
        "name_top_k_per_source": 2,
        "address_top_k_per_source": 1,
        "name_min_score": 0.0,
        "address_min_score": 0.0,
        "ngram_min": 2,
        "ngram_max": 3,
        "threads": 1,
    },
    "dense": {"enabled": False},
}

STAGE3_SETTINGS = {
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


def test_stage_2_generates_candidates_and_recall_report(tmp_path: Path) -> None:
    dataset, interim, candidates = tmp_path / "dataset", tmp_path / "interim", tmp_path / "candidates"
    interim.mkdir()
    train = dataset / "train"
    train.mkdir(parents=True)
    records = [
        _record("S1-1", "S1", "Acme Corporation", "1 Main St, Austin, TX 78701", "US"),
        _record("S1-2", "S1", "Beta LLC", "2 Oak Rd, Dallas, TX 75001", "US"),
        _record("S2-1", "S2", "ACME CORP", "1 Main Street, Austin, TX 78701", "US"),
        _record("S2-2", "S2", "Unrelated Shop", "99 Other St, Miami, FL 33101", "US"),
        _record("S3-1", "S3", "Beta L.L.C.", "2 Oak Road, Dallas, TX 75001", "US"),
        _record("S3-2", "S3", "Noise Store", "22 Noise Rd, Boston, MA 02101", "US"),
    ]
    pq.write_table(pa.Table.from_pylist(records, schema=NORM_SCHEMA), interim / "train_norm.parquet")
    (interim / "stage_1_train_report.json").write_text(
        json.dumps({"status": "passed", "config_hash": "stage1-test"}), "utf-8"
    )
    (train / "train_ground_truth.tsv").write_text(
        "source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1\nS1-2\tS3-1\n", "utf-8"
    )
    report = run_stage_2(
        split="train", dataset_dir=dataset, interim_dir=interim,
        candidates_dir=candidates, settings=SETTINGS,
    )
    assert report["status"] == "passed"
    assert report["acceptance_passed"] is True
    assert report["metrics"]["pair_completeness"] == 1.0
    assert report["metrics"]["max_candidates_per_s1"] <= 3
    table = pq.read_table(candidates / "train_pairs.parquet")
    pairs = set(zip(table["s1_id"].to_pylist(), table["cand_id"].to_pylist()))
    assert ("S1-1", "S2-1") in pairs
    assert ("S1-2", "S3-1") in pairs
    assert all(value == 0.0 for value in table["ann_cos"].to_pylist())
    assert (candidates / "stage_2_train_report.json").is_file()

    stage3 = run_stage_3(
        split="train", dataset_dir=dataset, interim_dir=interim,
        candidates_dir=candidates, features_dir=tmp_path / "features",
        settings=STAGE3_SETTINGS,
    )
    assert stage3["pairs"] == table.num_rows
    assert stage3["positive_pairs"] == 2
