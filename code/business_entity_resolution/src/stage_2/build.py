"""Stage 2 orchestration and blocking-recall validation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import psutil
import pyarrow.parquet as pq

from .exact import write_exact_edges
from .schema import PAIR_SCHEMA
from .tfidf import write_tfidf_edges


class Stage2Error(RuntimeError):
    """Raised when candidate generation violates its stage contract."""


def _run_with_heartbeat(label: str, interval: float, operation: Any) -> Any:
    """Report liveness around long native DuckDB calls that cannot expose row progress."""
    stopped = threading.Event()
    started = time.perf_counter()

    def heartbeat() -> None:
        while not stopped.wait(max(5.0, interval)):
            elapsed = time.perf_counter() - started
            print(
                f"[Stage 2] {label} still running | elapsed {elapsed / 60:.1f} min",
                file=sys.stderr,
                flush=True,
            )

    thread = threading.Thread(target=heartbeat, name="stage-2-heartbeat", daemon=True)
    thread.start()
    try:
        return operation()
    finally:
        stopped.set()
        thread.join(timeout=1)


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''").replace("\\", "/")


def _safe_remove_tree(path: Path, required_parent: Path) -> None:
    resolved = path.resolve()
    parent = required_parent.resolve()
    if resolved.parent != parent or not resolved.name.startswith(".stage_2_"):
        raise Stage2Error(f"refusing to remove unexpected work directory: {resolved}")
    shutil.rmtree(resolved, ignore_errors=True)


def _write_dense_edges(
    connection: duckdb.DuckDBPyConnection, input_path: Path, output_path: Path
) -> int:
    columns = set(pq.ParquetFile(input_path).schema_arrow.names)
    required = {"s1_id", "cand_id", "ann_cos", "ann_rank"}
    if missing := required - columns:
        raise Stage2Error(f"dense edge artifact is missing columns {sorted(missing)}")
    connection.execute(
        f"""
        COPY (
            SELECT s1_id, cand_id, 4::UTINYINT AS blocker_mask,
                   0.0::FLOAT AS tfidf_score, 0::USMALLINT AS tfidf_rank,
                   CAST(ann_cos AS FLOAT) AS ann_cos,
                   CAST(ann_rank AS USMALLINT) AS ann_rank
            FROM read_parquet('{_sql_path(input_path)}')
        ) TO '{_sql_path(output_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    parquet = pq.ParquetFile(output_path)
    rows = parquet.metadata.num_rows
    parquet.close()
    return rows


def _union_and_cap(
    connection: duckdb.DuckDBPyConnection,
    work_dir: Path,
    output_path: Path,
    max_candidates: int,
    compression: str,
) -> None:
    temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        connection.execute(
            f"""
            COPY (
                WITH combined AS (
                    SELECT s1_id, cand_id,
                           bit_or(blocker_mask)::UTINYINT AS blocker_mask,
                           max(tfidf_score)::FLOAT AS tfidf_score,
                           coalesce(min(nullif(tfidf_rank, 0)), 0)::USMALLINT AS tfidf_rank,
                           max(ann_cos)::FLOAT AS ann_cos,
                           coalesce(min(nullif(ann_rank, 0)), 0)::USMALLINT AS ann_rank
                    FROM read_parquet('{_sql_path(work_dir)}/*.parquet')
                    GROUP BY s1_id, cand_id
                ), scored AS (
                    SELECT *, bit_count(blocker_mask)::UTINYINT AS blocker_votes,
                           row_number() OVER (
                               PARTITION BY s1_id
                               ORDER BY ((blocker_mask & 1) <> 0) DESC,
                                        greatest(tfidf_score, ann_cos) DESC,
                                        bit_count(blocker_mask) DESC,
                                        cand_id
                           ) AS final_rank
                    FROM combined
                )
                SELECT s1_id, cand_id, blocker_mask, tfidf_score, tfidf_rank,
                       ann_cos, ann_rank, blocker_votes
                FROM scored WHERE final_rank <= {int(max_candidates)}
                ORDER BY s1_id, final_rank, cand_id
            ) TO '{_sql_path(temporary)}' (FORMAT PARQUET, COMPRESSION {compression.upper()})
            """
        )
        os.replace(temporary, output_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _validate_output(
    connection: duckdb.DuckDBPyConnection,
    split: str,
    output_path: Path,
    norm_path: Path,
    gt_path: Path,
    max_candidates: int,
) -> dict[str, Any]:
    output = _sql_path(output_path)
    norm = _sql_path(norm_path)
    parquet = pq.ParquetFile(output_path)
    rows, schema = parquet.metadata.num_rows, parquet.schema_arrow
    parquet.close()
    if schema != PAIR_SCHEMA:
        raise Stage2Error("candidate Parquet schema does not match the Stage 2 contract")
    duplicate = connection.execute(
        f"SELECT s1_id, cand_id FROM read_parquet('{output}') "
        "GROUP BY s1_id, cand_id HAVING count(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate:
        raise Stage2Error(f"duplicate candidate pair: {duplicate}")
    invalid = connection.execute(
        f"SELECT count(*) FROM read_parquet('{output}') "
        "WHERE NOT starts_with(s1_id, 'S1-') OR "
        "(NOT starts_with(cand_id, 'S2-') AND NOT starts_with(cand_id, 'S3-'))"
    ).fetchone()[0]
    if invalid:
        raise Stage2Error(f"candidate output contains {invalid} invalid ID pairs")
    max_seen = connection.execute(
        f"SELECT coalesce(max(n), 0) FROM (SELECT count(*) n FROM read_parquet('{output}') GROUP BY s1_id)"
    ).fetchone()[0]
    if max_seen > max_candidates:
        raise Stage2Error(f"candidate cap violated: observed {max_seen}, configured {max_candidates}")

    distribution = connection.execute(
        f"""
        WITH counts AS (
            SELECT s.entity_id, count(p.cand_id) AS n
            FROM read_parquet('{norm}') s
            LEFT JOIN read_parquet('{output}') p ON p.s1_id = s.entity_id
            WHERE s.source = 'S1' GROUP BY s.entity_id
        )
        SELECT avg(n), median(n), quantile_cont(n, 0.95), max(n), sum(n = 0)
        FROM counts
        """
    ).fetchone()
    blocker_counts = connection.execute(
        f"""
        SELECT sum((blocker_mask & 1) <> 0), sum((blocker_mask & 2) <> 0),
               sum((blocker_mask & 4) <> 0), sum((blocker_mask & 8) <> 0)
        FROM read_parquet('{output}')
        """
    ).fetchone()
    universe = connection.execute(
        f"""
        WITH counts AS (
            SELECT country, sum(source = 'S1')::HUGEINT AS s1,
                   sum(source IN ('S2', 'S3'))::HUGEINT AS candidates
            FROM read_parquet('{norm}') GROUP BY country
        ) SELECT sum(s1 * candidates) FROM counts
        """
    ).fetchone()[0]
    metrics: dict[str, Any] = {
        "pairs": rows,
        "mean_candidates_per_s1": float(distribution[0]),
        "median_candidates_per_s1": float(distribution[1]),
        "p95_candidates_per_s1": float(distribution[2]),
        "max_candidates_per_s1": int(distribution[3]),
        "s1_with_zero_candidates": int(distribution[4]),
        "reduction_ratio": 1.0 - rows / float(universe),
        "pairs_by_blocker": {
            "key": int(blocker_counts[0]), "tfidf_name": int(blocker_counts[1]),
            "dense_ann": int(blocker_counts[2]), "address": int(blocker_counts[3]),
        },
    }
    if split == "train":
        gt = _sql_path(gt_path)
        recall_rows = connection.execute(
            f"""
            WITH gt AS (
                SELECT source1_entity_id AS s1_id,
                       UNNEST(string_split(coalesce(matched_entity_ids, ''), ',')) AS cand_id
                FROM read_csv('{gt}', delim='\t', header=true, all_varchar=true, quote='')
                WHERE coalesce(matched_entity_ids, '') <> ''
            ), scored AS (
                SELECT s.country, gt.s1_id, gt.cand_id, p.blocker_mask
                FROM gt
                JOIN read_parquet('{norm}') s ON s.entity_id = gt.s1_id
                LEFT JOIN read_parquet('{output}') p
                  ON p.s1_id = gt.s1_id AND p.cand_id = gt.cand_id
            )
            SELECT country, count(*) AS links, count(blocker_mask) AS covered,
                   sum((blocker_mask & 1) <> 0) AS key_covered,
                   sum((blocker_mask & 2) <> 0) AS name_covered,
                   sum((blocker_mask & 4) <> 0) AS ann_covered,
                   sum((blocker_mask & 8) <> 0) AS address_covered
            FROM scored GROUP BY country ORDER BY country
            """
        ).fetchall()
        total = sum(row[1] for row in recall_rows)
        covered = sum(row[2] for row in recall_rows)
        metrics["ground_truth_links"] = total
        metrics["covered_ground_truth_links"] = covered
        metrics["pair_completeness"] = covered / total if total else 1.0
        metrics["pair_completeness_by_country"] = {
            row[0]: row[2] / row[1] if row[1] else 1.0 for row in recall_rows
        }
        metrics["ground_truth_coverage_by_blocker"] = {
            "key": sum(row[3] for row in recall_rows) / total,
            "tfidf_name": sum(row[4] for row in recall_rows) / total,
            "dense_ann": sum(row[5] for row in recall_rows) / total,
            "address": sum(row[6] for row in recall_rows) / total,
        }
    return metrics


def _hash_config(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def run_stage_2(
    *,
    split: str,
    dataset_dir: Path,
    interim_dir: Path,
    candidates_dir: Path,
    settings: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Generate, union, cap and validate candidates for one split."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    norm_path = interim_dir / f"{split}_norm.parquet"
    stage1_report_path = interim_dir / f"stage_1_{split}_report.json"
    if not norm_path.is_file() or not stage1_report_path.is_file():
        raise Stage2Error(f"Stage 1 artifacts are missing for {split}")
    stage1 = json.loads(stage1_report_path.read_text("utf-8"))
    if stage1.get("status") != "passed":
        raise Stage2Error(f"Stage 1 report did not pass for {split}")
    minimum_memory = float(settings.get("min_available_memory_gb", 0))
    available_memory = psutil.virtual_memory().available / 1024**3
    if settings["tfidf"]["enabled"] and available_memory < minimum_memory:
        raise Stage2Error(
            f"only {available_memory:.1f} GiB RAM is currently available; Stage 2 requires "
            f"at least {minimum_memory:.1f} GiB. Close memory-heavy applications and retry."
        )

    candidates_dir.mkdir(parents=True, exist_ok=True)
    output_path = candidates_dir / f"{split}_pairs.parquet"
    report_path = candidates_dir / f"stage_2_{split}_report.json"
    existing = [path for path in (output_path, report_path) if path.exists()]
    if existing and not force:
        raise Stage2Error(
            f"Stage 2 outputs already exist ({', '.join(map(str, existing))}); pass --force to replace"
        )

    work_dir = candidates_dir / f".stage_2_{split}_{uuid.uuid4().hex}"
    work_dir.mkdir()
    connection = duckdb.connect()
    connection.execute(f"SET memory_limit = '{settings['duckdb_memory_limit']}'")
    connection.execute(f"SET threads = {int(settings['duckdb_threads'])}")
    duck_tmp = work_dir / "duckdb_tmp"
    duck_tmp.mkdir()
    connection.execute(f"SET temp_directory = '{_sql_path(duck_tmp)}'")
    started = time.perf_counter()
    edge_stats: dict[str, Any] = {}
    try:
        countries = [row[0] for row in connection.execute(
            f"SELECT DISTINCT country FROM read_parquet('{_sql_path(norm_path)}') ORDER BY country"
        ).fetchall()]
        print(f"[Stage 2][{split}] exact/key blocking", file=sys.stderr, flush=True)
        exact_path = work_dir / "exact_edges.parquet"
        _run_with_heartbeat(
            f"{split} exact/key blocking",
            float(settings["progress_interval_seconds"]),
            lambda: write_exact_edges(
                connection, norm_path, exact_path, int(settings["exact_max_block_size"])
            ),
        )
        exact_parquet = pq.ParquetFile(exact_path)
        edge_stats["exact_edges"] = exact_parquet.metadata.num_rows
        exact_parquet.close()

        if settings["tfidf"]["enabled"]:
            print(f"[Stage 2][{split}] sparse TF-IDF blocking", file=sys.stderr, flush=True)
            tfidf_settings = {**settings["tfidf"], "batch_rows": settings["batch_rows"]}
            edge_stats.update(write_tfidf_edges(
                connection=connection, norm_path=norm_path,
                output_path=work_dir / "tfidf_edges.parquet", countries=countries,
                settings=tfidf_settings,
                compression=settings["parquet_compression"],
                compression_level=int(settings["parquet_compression_level"]),
            ))
        if settings["dense"]["enabled"]:
            dense_input = candidates_dir / f"{split}_dense_edges.parquet"
            if not dense_input.is_file():
                raise Stage2Error(
                    f"dense blocker enabled but precomputed artifact is missing: {dense_input}"
                )
            edge_stats["dense_edges"] = _write_dense_edges(
                connection, dense_input, work_dir / "dense_edges.parquet"
            )
        else:
            edge_stats["dense_edges"] = 0

        print(f"[Stage 2][{split}] union, dedupe and cap", file=sys.stderr, flush=True)
        _run_with_heartbeat(
            f"{split} union/dedupe/cap",
            float(settings["progress_interval_seconds"]),
            lambda: _union_and_cap(
                connection, work_dir, output_path, int(settings["max_candidates_per_s1"]),
                settings["parquet_compression"],
            ),
        )
        metrics = _validate_output(
            connection, split, output_path, norm_path,
            dataset_dir / "train" / "train_ground_truth.tsv",
            int(settings["max_candidates_per_s1"]),
        )
        overall_ok = (
            split != "train" or
            metrics["pair_completeness"] >= float(settings["acceptance_pair_completeness"])
        )
        countries_ok = (
            split != "train" or all(
                value >= float(settings["acceptance_country_completeness"])
                for value in metrics["pair_completeness_by_country"].values()
            )
        )
        candidate_ok = metrics["mean_candidates_per_s1"] <= float(settings["max_candidates_per_s1"])
        acceptance_passed = overall_ok and countries_ok and candidate_ok
        if settings.get("enforce_acceptance", False) and not acceptance_passed:
            raise Stage2Error(f"Stage 2 acceptance criteria failed: {metrics}")
    except BaseException:
        connection.close()
        _safe_remove_tree(work_dir, candidates_dir)
        raise
    connection.close()
    _safe_remove_tree(work_dir, candidates_dir)

    report = {
        "stage": 2,
        "split": split,
        "status": "passed",
        "acceptance_passed": acceptance_passed,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "config_hash": _hash_config({
            "stage_2": settings,
            "stage_1_config_hash": stage1["config_hash"],
        }),
        "input_stage_1_config_hash": stage1["config_hash"],
        "output": str(output_path),
        "countries": countries,
        "edge_counts_before_union": edge_stats,
        "metrics": metrics,
        "acceptance_thresholds": {
            "overall_pair_completeness": settings["acceptance_pair_completeness"],
            "per_country_pair_completeness": settings["acceptance_country_completeness"],
            "mean_candidates_per_s1": settings["max_candidates_per_s1"],
        },
        "dense_ann": {
            "enabled": bool(settings["dense"]["enabled"]),
            "note": (
                "Precomputed dense edges were included."
                if settings["dense"]["enabled"]
                else "Disabled for the local 4 GB GPU/16 GB RAM environment; ann_cos and ann_rank remain zero."
            ),
        },
        "documented_boundaries": [
            "Blocking is partitioned by the open-set country value because Stage 0 found zero train cross-country links.",
            "Sparse TF-IDF is independently fitted per country and candidate source to bound memory.",
            "Address-only TF-IDF is additionally partitioned by parsed state; pairs with conflicting/missing state rely on the other blockers.",
            "The hard per-S1 cap prioritizes exact-key hits before sparse/dense similarity.",
            "Dense ANN is only represented when a real precomputed dense-edge artifact is supplied.",
        ],
    }
    temporary_report = report_path.with_name(f".{report_path.name}.{uuid.uuid4().hex}.tmp")
    temporary_report.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    os.replace(temporary_report, report_path)
    return report
