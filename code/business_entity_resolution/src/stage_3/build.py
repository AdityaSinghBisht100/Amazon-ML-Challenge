"""Out-of-core Stage 3 pair-feature builder."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
import uuid
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .features import FEATURE_NAMES, compute_features
from .schema import feature_schema


class Stage3Error(RuntimeError):
    """Raised when Stage 3 cannot satisfy its input or output contract."""


NORMALIZED_FIELDS = (
    "name_raw", "name_norm", "name_accentless", "name_core", "name_translit",
    "name_sorted_tokens", "name_nospace", "legal_form", "aliases", "domain_tokens",
    "metaphone_keys", "addr_norm", "house_no", "street", "unit", "locality", "city",
    "state_std", "postcode", "country",
)


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''").replace("\\", "/")


def _format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "unknown"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class _Progress:
    def __init__(self, split: str, total: int, interval: float) -> None:
        self.split, self.total, self.interval = split, total, interval
        self.done = 0
        self.started = time.perf_counter()
        self.last = 0.0
        print(
            f"[Stage 3][{split}] building {len(FEATURE_NAMES)} features for {total:,} pairs",
            file=sys.stderr, flush=True,
        )

    def update(self, count: int, *, force: bool = False) -> None:
        self.done += count
        now = time.perf_counter()
        if not force and now - self.last < self.interval:
            return
        elapsed = max(now - self.started, 1e-9)
        rate = self.done / elapsed
        eta = (self.total - self.done) / rate if rate else float("inf")
        print(
            f"[Stage 3][{self.split}] {self.done:,}/{self.total:,} "
            f"({100 * self.done / self.total:5.1f}%) | {rate:,.0f} pairs/s | "
            f"ETA {_format_duration(eta)}",
            file=sys.stderr, flush=True,
        )
        self.last = now


_WORKER_IDF: dict[str, float] = {}
_WORKER_RARE_THRESHOLD = 8.0
_WORKER_INCLUDE_LABEL = False


def _initialize_worker(idf: dict[str, float], rare_threshold: float, include_label: bool) -> None:
    global _WORKER_IDF, _WORKER_RARE_THRESHOLD, _WORKER_INCLUDE_LABEL
    _WORKER_IDF = idf
    _WORKER_RARE_THRESHOLD = rare_threshold
    _WORKER_INCLUDE_LABEL = include_label


def _transform_batch(
    batch: pa.RecordBatch,
    idf: dict[str, float],
    rare_threshold: float,
    include_label: bool,
) -> tuple[pa.Table, dict[str, int]]:
    rows = batch.to_pylist()
    matrix = np.empty((len(rows), len(FEATURE_NAMES)), dtype=np.float32)
    positives = 0
    for index, row in enumerate(rows):
        matrix[index, :] = compute_features(row, idf, rare_threshold)
        if include_label:
            positives += int(row["label"])
    finite = np.isfinite(matrix)
    invalid = int(matrix.size - finite.sum())
    if invalid:
        raise Stage3Error(f"generated {invalid} NaN/Inf feature values")
    arrays: list[pa.Array | pa.ChunkedArray] = [
        batch.column(batch.schema.get_field_index("s1_id")),
        batch.column(batch.schema.get_field_index("cand_id")),
    ]
    arrays.extend(pa.array(matrix[:, index], type=pa.float32()) for index in range(matrix.shape[1]))
    if include_label:
        arrays.append(pa.array([int(row["label"]) for row in rows], type=pa.int8()))
    table = pa.Table.from_arrays(arrays, schema=feature_schema(include_label))
    return table, {"rows": len(rows), "positives": positives, "invalid_values": invalid}


def _worker_transform(batch: pa.RecordBatch) -> tuple[pa.Table, dict[str, int]]:
    return _transform_batch(
        batch, _WORKER_IDF, _WORKER_RARE_THRESHOLD, _WORKER_INCLUDE_LABEL
    )


def _candidate_columns(path: Path) -> set[str]:
    parquet = pq.ParquetFile(path)
    columns = set(parquet.schema_arrow.names)
    parquet.close()
    required = {"s1_id", "cand_id"}
    missing = required - columns
    if missing:
        raise Stage3Error(
            f"{path} is not a Stage 2 candidate artifact; missing columns {sorted(missing)}"
        )
    return columns


def _build_idf_artifact(
    connection: duckdb.DuckDBPyConnection,
    norm_path: Path,
    output_path: Path,
    force: bool,
) -> dict[str, float]:
    if force or not output_path.is_file():
        temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
        query = f"""
            COPY (
                WITH s1 AS (
                    SELECT entity_id, name_core
                    FROM read_parquet('{_sql_path(norm_path)}')
                    WHERE source = 'S1'
                ), tokens AS (
                    SELECT entity_id, token
                    FROM s1, UNNEST(string_split(name_core, ' ')) AS value(token)
                    WHERE token <> ''
                ), counts AS (
                    SELECT token, count(DISTINCT entity_id) AS document_frequency
                    FROM tokens GROUP BY token
                ), totals AS (SELECT count(*)::DOUBLE AS documents FROM s1)
                SELECT token, document_frequency,
                       CAST(ln((documents + 1.0) / (document_frequency + 1.0)) + 1.0 AS FLOAT) AS idf
                FROM counts, totals
                ORDER BY token
            ) TO '{_sql_path(temporary)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
        try:
            connection.execute(query)
            os.replace(temporary, output_path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    table = pq.read_table(output_path, columns=["token", "idf"])
    return dict(zip(table["token"].to_pylist(), table["idf"].to_pylist()))


def _optional(columns: set[str], name: str, default: str, cast: str) -> str:
    return f"CAST({name} AS {cast})" if name in columns else f"CAST({default} AS {cast})"


def _joined_query(
    *,
    split: str,
    candidates_path: Path,
    norm_path: Path,
    gt_path: Path,
    columns: set[str],
) -> str:
    blocker_mask = _optional(columns, "blocker_mask", "0", "INTEGER")
    tfidf = _optional(columns, "tfidf_score", "0.0", "DOUBLE")
    tfidf_rank = _optional(columns, "tfidf_rank", "0", "INTEGER")
    ann_cos = _optional(columns, "ann_cos", "0.0", "DOUBLE")
    ann_rank = _optional(columns, "ann_rank", "0", "INTEGER")
    if "label" in columns:
        label_cte = ""
        label_join = ""
        label_select = ", CAST(p.pair_label AS TINYINT) AS label" if split == "train" else ""
    elif split == "train":
        label_cte = f""",
            gt AS (
                SELECT source1_entity_id AS s1_id,
                       UNNEST(string_split(coalesce(matched_entity_ids, ''), ',')) AS cand_id
                FROM read_csv('{_sql_path(gt_path)}', delim='\t', header=true,
                              all_varchar=true, quote='')
                WHERE coalesce(matched_entity_ids, '') <> ''
            )"""
        label_join = "LEFT JOIN gt ON gt.s1_id = p.s1_id AND gt.cand_id = p.cand_id"
        label_select = ", CAST(gt.cand_id IS NOT NULL AS TINYINT) AS label"
    else:
        label_cte = label_join = label_select = ""

    normalized_select = ",\n".join(
        [f"s.{field} AS s1_{field}, c.{field} AS cand_{field}" for field in NORMALIZED_FIELDS]
    )
    return f"""
        WITH pairs_raw AS (
            SELECT s1_id, cand_id,
                   {blocker_mask} AS blocker_mask,
                   {tfidf} AS input_tfidf_score,
                   {tfidf_rank} AS input_tfidf_rank,
                   {ann_cos} AS input_ann_cos,
                   {ann_rank} AS input_ann_rank
                   {', CAST(label AS TINYINT) AS pair_label' if 'label' in columns else ''}
            FROM read_parquet('{_sql_path(candidates_path)}')
        ), scored AS (
            SELECT *, greatest(
                input_tfidf_score,
                input_ann_cos,
                CASE WHEN (blocker_mask & 1) <> 0 THEN 1.0 ELSE 0.0 END
            ) AS retrieval_score
            FROM pairs_raw
        ), ranked AS (
            SELECT *,
                row_number() OVER (PARTITION BY s1_id ORDER BY retrieval_score DESC, cand_id) AS retrieval_rank_s1,
                count(*) OVER (PARTITION BY s1_id) AS candidates_per_s1,
                max(retrieval_score) OVER (PARTITION BY s1_id) AS s1_best_score,
                lead(retrieval_score) OVER (PARTITION BY s1_id ORDER BY retrieval_score DESC, cand_id) AS s1_next_score,
                row_number() OVER (PARTITION BY cand_id ORDER BY retrieval_score DESC, s1_id) AS competing_s1_rank,
                count(*) OVER (PARTITION BY cand_id) AS competing_s1_count,
                max(retrieval_score) OVER (PARTITION BY cand_id) AS candidate_best_score,
                lead(retrieval_score) OVER (PARTITION BY cand_id ORDER BY retrieval_score DESC, s1_id) AS candidate_next_score
            FROM scored
        ), p AS (
            SELECT *,
                s1_best_score - retrieval_score AS retrieval_gap_to_s1_best,
                CASE WHEN retrieval_rank_s1 = 1
                     THEN retrieval_score - coalesce(s1_next_score, retrieval_score)
                     ELSE retrieval_score - s1_best_score END AS retrieval_margin_to_next_s1_candidate,
                candidate_best_score - retrieval_score AS retrieval_gap_to_candidate_best,
                CASE WHEN competing_s1_rank = 1
                     THEN retrieval_score - coalesce(candidate_next_score, retrieval_score)
                     ELSE retrieval_score - candidate_best_score END AS candidate_owner_margin
            FROM ranked
        ), name_frequency AS (
            SELECT name_core, count(*) AS name_frequency_s1
            FROM read_parquet('{_sql_path(norm_path)}')
            WHERE source = 'S1' GROUP BY name_core
        )
        {label_cte}
        SELECT p.* EXCLUDE (s1_best_score, s1_next_score, candidate_best_score, candidate_next_score{', pair_label' if 'label' in columns else ''}),
               nf.name_frequency_s1,
               {normalized_select}
               {label_select}
        FROM p
        JOIN read_parquet('{_sql_path(norm_path)}') s
          ON s.entity_id = p.s1_id AND s.source = 'S1'
        JOIN read_parquet('{_sql_path(norm_path)}') c
          ON c.entity_id = p.cand_id AND c.source IN ('S2', 'S3')
        LEFT JOIN name_frequency nf ON nf.name_core = s.name_core
        {label_join}
        ORDER BY p.s1_id, p.retrieval_rank_s1, p.cand_id
    """


def _config_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def run_stage_3(
    *,
    split: str,
    dataset_dir: Path,
    interim_dir: Path,
    candidates_dir: Path,
    features_dir: Path,
    settings: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Build fixed-schema numeric pair features for one split."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    norm_path = interim_dir / f"{split}_norm.parquet"
    stage1_report_path = interim_dir / f"stage_1_{split}_report.json"
    candidates_path = candidates_dir / f"{split}_pairs.parquet"
    if not norm_path.is_file() or not stage1_report_path.is_file():
        raise Stage3Error(f"Stage 1 artifacts are missing for {split}")
    if not candidates_path.is_file():
        raise Stage3Error(
            f"Stage 2 candidate artifact is missing: {candidates_path}. "
            "Expected columns: s1_id, cand_id, blocker_mask, tfidf_score, ann_cos, ann_rank."
        )
    stage1_report = json.loads(stage1_report_path.read_text("utf-8"))
    if stage1_report.get("status") != "passed":
        raise Stage3Error(f"Stage 1 report did not pass for {split}")
    columns = _candidate_columns(candidates_path)
    candidates_parquet = pq.ParquetFile(candidates_path)
    pair_count = candidates_parquet.metadata.num_rows
    candidates_parquet.close()
    if pair_count == 0:
        raise Stage3Error("Stage 2 candidate artifact contains zero pairs")

    features_dir.mkdir(parents=True, exist_ok=True)
    output_path = features_dir / f"{split}_feat.parquet"
    report_path = features_dir / f"stage_3_{split}_report.json"
    idf_path = features_dir / f"{split}_name_idf.parquet"
    existing = [path for path in (output_path, report_path) if path.exists()]
    if existing and not force:
        raise Stage3Error(
            f"Stage 3 outputs already exist ({', '.join(map(str, existing))}); pass --force to replace"
        )

    duplicate_check = None
    connection = duckdb.connect()
    connection.execute(f"SET memory_limit = '{settings['duckdb_memory_limit']}'")
    connection.execute(f"SET threads = {int(settings['duckdb_threads'])}")
    temp_directory = features_dir / ".duckdb_tmp"
    temp_directory.mkdir(exist_ok=True)
    connection.execute(f"SET temp_directory = '{_sql_path(temp_directory)}'")
    candidate_sql = _sql_path(candidates_path)
    duplicate_check = connection.execute(
        f"SELECT s1_id, cand_id, count(*) AS n FROM read_parquet('{candidate_sql}') "
        "GROUP BY s1_id, cand_id HAVING count(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate_check:
        connection.close()
        raise Stage3Error(f"duplicate Stage 2 pair: {duplicate_check[0]}, {duplicate_check[1]}")
    bad_ids = connection.execute(
        f"SELECT count(*) FROM read_parquet('{candidate_sql}') "
        "WHERE NOT starts_with(s1_id, 'S1-') OR "
        "(NOT starts_with(cand_id, 'S2-') AND NOT starts_with(cand_id, 'S3-'))"
    ).fetchone()[0]
    if bad_ids:
        connection.close()
        raise Stage3Error(f"Stage 2 contains {bad_ids} invalid source/candidate ID pairs")

    idf = _build_idf_artifact(connection, norm_path, idf_path, force)
    include_label = split == "train"
    schema = feature_schema(include_label)
    estimated_raw_bytes = pair_count * len(FEATURE_NAMES) * 4
    free_bytes = shutil.disk_usage(features_dir).free
    if free_bytes < min(5 * 1024**3, estimated_raw_bytes // 3):
        connection.close()
        raise Stage3Error(
            f"insufficient free space: {free_bytes / 1024**3:.1f} GiB available; "
            f"raw numeric matrix estimate is {estimated_raw_bytes / 1024**3:.1f} GiB"
        )

    query = _joined_query(
        split=split,
        candidates_path=candidates_path,
        norm_path=norm_path,
        gt_path=dataset_dir / "train" / "train_ground_truth.tsv",
        columns=columns,
    )
    reader = connection.execute(query).fetch_record_batch(int(settings["batch_rows"]))
    temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    writer: pq.ParquetWriter | None = None
    progress = _Progress(split, pair_count, float(settings["progress_interval_seconds"]))
    totals = {"rows": 0, "positives": 0, "invalid_values": 0}
    executor: ProcessPoolExecutor | None = None
    try:
        writer = pq.ParquetWriter(
            temporary, schema,
            compression=settings["parquet_compression"],
            compression_level=settings.get("parquet_compression_level"),
            use_dictionary=False,
            write_statistics=True,
        )
        workers = int(settings.get("workers", 1))
        if workers > 1:
            executor = ProcessPoolExecutor(
                max_workers=workers,
                initializer=_initialize_worker,
                initargs=(idf, float(settings["rare_token_idf_threshold"]), include_label),
            )
        pending = deque()

        def consume(result: tuple[pa.Table, dict[str, int]]) -> None:
            table, stats = result
            writer.write_table(table, row_group_size=int(settings["parquet_row_group_size"]))
            for key, value in stats.items():
                totals[key] += value
            progress.update(table.num_rows)

        for batch in reader:
            if executor is None:
                consume(_transform_batch(
                    batch, idf, float(settings["rare_token_idf_threshold"]), include_label
                ))
            else:
                pending.append(executor.submit(_worker_transform, batch))
                if len(pending) >= int(settings["max_pending_batches"]):
                    consume(pending.popleft().result())
        while pending:
            consume(pending.popleft().result())
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
            executor = None
        writer.close()
        writer = None
        connection.close()
        if totals["rows"] != pair_count:
            raise Stage3Error(
                f"joined/featured {totals['rows']} pairs but Stage 2 contains {pair_count}; "
                "candidate IDs may be missing from Stage 1"
            )
        written = pq.ParquetFile(temporary)
        actual_rows, actual_schema = written.metadata.num_rows, written.schema_arrow
        written.close()
        if actual_rows != pair_count or actual_schema != schema:
            raise Stage3Error("written Stage 3 Parquet failed row-count or schema verification")
        os.replace(temporary, output_path)
        progress.update(0, force=True)
    except BaseException:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if writer is not None:
            writer.close()
        connection.close()
        temporary.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(temp_directory, ignore_errors=True)

    report = {
        "stage": 3,
        "split": split,
        "status": "passed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": _config_hash({
            "stage_3": settings,
            "stage_1_config_hash": stage1_report["config_hash"],
            "candidate_columns": sorted(columns),
            "feature_names": FEATURE_NAMES,
        }),
        "input_stage_1_config_hash": stage1_report["config_hash"],
        "candidate_artifact": str(candidates_path),
        "normalized_artifact": str(norm_path),
        "idf_artifact": str(idf_path),
        "output": str(output_path),
        "pairs": totals["rows"],
        "positive_pairs": totals["positives"] if include_label else None,
        "positive_rate": totals["positives"] / totals["rows"] if include_label else None,
        "features": len(FEATURE_NAMES),
        "invalid_numeric_values": totals["invalid_values"],
        "estimated_uncompressed_numeric_gib": estimated_raw_bytes / 1024**3,
        "documented_boundaries": [
            "Country identity is excluded; only country equality is emitted.",
            "TF-IDF/ANN values are carried from Stage 2 and are zero when the optional columns are absent.",
            "BM25 and separate name/address vector similarities require Stage 2 artifacts and are not fabricated here.",
            "IDF statistics are computed independently from the S1 records of each split without labels.",
        ],
    }
    temporary_report = report_path.with_name(f".{report_path.name}.{uuid.uuid4().hex}.tmp")
    temporary_report.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    os.replace(temporary_report, report_path)
    return report
