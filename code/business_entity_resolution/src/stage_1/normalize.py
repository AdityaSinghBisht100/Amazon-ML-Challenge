"""Stage 1 orchestration: normalize and enrich all records in a split."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from collections import defaultdict
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .address import parse_address
from .schema import NORM_SCHEMA
from .text import enrich_name
from .token_dictionary import mine_token_dictionary


class Stage1Error(RuntimeError):
    """Raised when Stage 1 inputs or outputs violate their contract."""


def _duration(seconds: float) -> str:
    if seconds == float("inf"):
        return "unknown"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class _ProgressReporter:
    def __init__(self, split: str, totals: dict[str, int], interval: float) -> None:
        self.split = split
        self.totals = totals
        self.total = sum(totals.values())
        self.completed_before_source = 0
        self.source = ""
        self.source_done = 0
        self.started = time.perf_counter()
        self.source_started = self.started
        self.last_print = 0.0
        self.interval = interval

    def start_source(self, source: str) -> None:
        self.source = source
        self.source_done = 0
        self.source_started = time.perf_counter()
        print(
            f"[Stage 1][{self.split}] starting {source}: {self.totals[source]:,} rows",
            file=sys.stderr,
            flush=True,
        )

    def update(self, rows: int, *, force: bool = False) -> None:
        self.source_done += rows
        now = time.perf_counter()
        if not force and now - self.last_print < self.interval:
            return
        elapsed = max(now - self.started, 1e-9)
        overall_done = self.completed_before_source + self.source_done
        rate = overall_done / elapsed
        eta = (self.total - overall_done) / rate if rate > 0 else float("inf")
        source_pct = 100.0 * self.source_done / self.totals[self.source]
        overall_pct = 100.0 * overall_done / self.total
        print(
            f"[Stage 1][{self.split}] {self.source} "
            f"{self.source_done:,}/{self.totals[self.source]:,} ({source_pct:5.1f}%) | "
            f"overall {overall_done:,}/{self.total:,} ({overall_pct:5.1f}%) | "
            f"{rate:,.0f} rows/s | ETA {_duration(eta)}",
            file=sys.stderr,
            flush=True,
        )
        self.last_print = now

    def finish_source(self) -> None:
        self.update(0, force=True)
        self.completed_before_source += self.source_done


def _load_stage_0_report(interim_dir: Path, split: str) -> dict[str, Any]:
    path = interim_dir / f"stage_0_{split}_report.json"
    if not path.is_file():
        raise Stage1Error(f"Stage 0 report is required before Stage 1: {path}")
    report = json.loads(path.read_text("utf-8"))
    if report.get("status") != "passed":
        raise Stage1Error(f"Stage 0 did not pass for split {split}")
    return report


def _load_or_mine_dictionary(
    *,
    split: str,
    dataset_dir: Path,
    interim_dir: Path,
    settings: dict[str, Any],
    force: bool,
) -> tuple[dict[str, str], dict[str, Any], Path]:
    path = interim_dir / "train_transliteration_tokens.json"
    if split == "train" and (force or not path.is_file()):
        payload = mine_token_dictionary(
            interim_dir=interim_dir,
            gt_path=dataset_dir / "train" / "train_ground_truth.tsv",
            output_path=path,
            min_count=int(settings["token_dictionary_min_count"]),
            min_confidence=float(settings["token_dictionary_min_confidence"]),
        )
    else:
        if not path.is_file():
            raise Stage1Error(
                "test normalization requires the train-mined transliteration dictionary; "
                "run Stage 1 for train first"
            )
        payload = json.loads(path.read_text("utf-8"))
        metadata = payload.get("metadata", {})
        expected = (
            int(settings["token_dictionary_min_count"]),
            float(settings["token_dictionary_min_confidence"]),
        )
        actual = (metadata.get("min_count"), metadata.get("min_confidence"))
        if actual != expected:
            raise Stage1Error(
                f"token dictionary settings {actual} do not match configured {expected}; "
                "rerun train Stage 1 with --force"
            )
    mapping = payload.get("mapping")
    if not isinstance(mapping, dict):
        raise Stage1Error(f"invalid token dictionary: {path}")
    return mapping, payload["metadata"], path


def _new_stats() -> dict[str, int]:
    return defaultdict(int)


def _finish_stats(raw: dict[str, dict[str, int]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, values in sorted(raw.items()):
        rows = values["rows"]
        counts = dict(sorted(values.items()))
        rates = {
            name.removesuffix("_count") + "_rate": value / rows if rows else 0.0
            for name, value in counts.items()
            if name.endswith("_count")
        }
        result[key] = {**counts, **rates}
    return result


def _transform_batch(
    batch: pa.RecordBatch,
    token_dictionary: dict[str, str],
    stats: dict[str, dict[str, int]],
) -> pa.Table:
    raw = batch.to_pydict()
    output: dict[str, list[Any]] = {field.name: [] for field in NORM_SCHEMA}
    for entity_id, source, name, address, country in zip(
        raw["entity_id"], raw["source"], raw["name_raw"], raw["addr_raw"], raw["country"]
    ):
        name_fields = enrich_name(name, token_dictionary)
        address_fields = parse_address(address, country)
        values = {
            "entity_id": entity_id,
            "source": source,
            "name_raw": name,
            "addr_raw": address,
            "country": country,
            **name_fields,
            **address_fields,
        }
        for field in NORM_SCHEMA:
            output[field.name].append(values[field.name])

        profile = stats[f"{source}|{country}"]
        profile["rows"] += 1
        profile[f"script_{name_fields['script']}_count"] += 1
        profile["legal_form_count"] += bool(name_fields["legal_form"])
        profile["alias_count"] += bool(name_fields["aliases"])
        profile["domain_count"] += bool(name_fields["domain_tokens"])
        profile["empty_name_norm_count"] += not bool(name_fields["name_norm"])
        profile["empty_addr_norm_count"] += not bool(address_fields["addr_norm"])
        profile["house_no_count"] += bool(address_fields["house_no"])
        profile["city_count"] += bool(address_fields["city"])
        profile["state_count"] += bool(address_fields["state_std"])
        profile["postcode_count"] += bool(address_fields["postcode"])
        if name_fields["script"] in {"devanagari", "kannada", "mixed"}:
            profile["nonlatin_name_count"] += 1
            profile["nonlatin_transliterated_count"] += bool(name_fields["name_translit"])
    return pa.Table.from_pydict(output, schema=NORM_SCHEMA)


_WORKER_TOKEN_DICTIONARY: dict[str, str] = {}


def _initialize_worker(token_dictionary: dict[str, str]) -> None:
    global _WORKER_TOKEN_DICTIONARY
    _WORKER_TOKEN_DICTIONARY = token_dictionary


def _transform_worker(batch: pa.RecordBatch) -> tuple[pa.Table, dict[str, dict[str, int]]]:
    local: dict[str, dict[str, int]] = defaultdict(_new_stats)
    table = _transform_batch(batch, _WORKER_TOKEN_DICTIONARY, local)
    return table, {key: dict(values) for key, values in local.items()}


def _merge_stats(
    target: dict[str, dict[str, int]], incoming: dict[str, dict[str, int]]
) -> None:
    for group, values in incoming.items():
        for name, value in values.items():
            target[group][name] += value


def _hash_payload(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_stage_1(
    *,
    split: str,
    dataset_dir: Path,
    interim_dir: Path,
    settings: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Normalize one complete split into a single Stage 1 Parquet artifact."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    stage0 = _load_stage_0_report(interim_dir, split)
    output_path = interim_dir / f"{split}_norm.parquet"
    report_path = interim_dir / f"stage_1_{split}_report.json"
    existing = [path for path in (output_path, report_path) if path.exists()]
    if existing and not force:
        raise Stage1Error(
            f"Stage 1 outputs already exist ({', '.join(map(str, existing))}); pass --force to replace"
        )

    token_dictionary, dictionary_metadata, dictionary_path = _load_or_mine_dictionary(
        split=split,
        dataset_dir=dataset_dir,
        interim_dir=interim_dir,
        settings=settings,
        force=force,
    )
    dictionary_sha256 = hashlib.sha256(dictionary_path.read_bytes()).hexdigest()
    temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    writer: pq.ParquetWriter | None = None
    stats: dict[str, dict[str, int]] = defaultdict(_new_stats)
    rows_by_source: dict[str, int] = {}
    expected_by_source = {
        source: int(stage0["sources"][source]["rows"])
        for source in ("S1", "S2", "S3")
    }
    progress = _ProgressReporter(
        split,
        expected_by_source,
        float(settings.get("progress_interval_seconds", 5)),
    )
    try:
        writer = pq.ParquetWriter(
            temporary,
            NORM_SCHEMA,
            compression=settings["parquet_compression"],
            compression_level=settings.get("parquet_compression_level"),
            use_dictionary=True,
            write_statistics=True,
        )
        worker_count = int(settings.get("workers", 1))
        executor = (
            ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_initialize_worker,
                initargs=(token_dictionary,),
            )
            if worker_count > 1 else None
        )
        try:
            for source in ("S1", "S2", "S3"):
                progress.start_source(source)
                input_path = interim_dir / f"{split}_{source.lower()}.parquet"
                if not input_path.is_file():
                    raise Stage1Error(f"missing Stage 0 artifact: {input_path}")
                parquet = pq.ParquetFile(input_path)
                expected = expected_by_source[source]
                if parquet.metadata.num_rows != expected:
                    raise Stage1Error(
                        f"{input_path}: metadata rows {parquet.metadata.num_rows} != Stage 0 report {expected}"
                    )
                source_rows = 0
                pending = deque()
                for batch in parquet.iter_batches(batch_size=int(settings["batch_rows"])):
                    if executor is None:
                        transformed = _transform_batch(batch, token_dictionary, stats)
                        writer.write_table(
                            transformed,
                            row_group_size=int(settings["parquet_row_group_size"]),
                        )
                        source_rows += transformed.num_rows
                        progress.update(transformed.num_rows)
                        continue
                    pending.append(executor.submit(_transform_worker, batch))
                    if len(pending) >= int(settings.get("max_pending_batches", 2)):
                        transformed, batch_stats = pending.popleft().result()
                        writer.write_table(
                            transformed,
                            row_group_size=int(settings["parquet_row_group_size"]),
                        )
                        _merge_stats(stats, batch_stats)
                        source_rows += transformed.num_rows
                        progress.update(transformed.num_rows)
                while pending:
                    transformed, batch_stats = pending.popleft().result()
                    writer.write_table(
                        transformed,
                        row_group_size=int(settings["parquet_row_group_size"]),
                    )
                    _merge_stats(stats, batch_stats)
                    source_rows += transformed.num_rows
                    progress.update(transformed.num_rows)
                parquet.close()
                if source_rows != expected:
                    raise Stage1Error(f"{source}: transformed {source_rows} rows, expected {expected}")
                rows_by_source[source] = source_rows
                progress.finish_source()
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        writer.close()
        writer = None
        written = pq.ParquetFile(temporary)
        total_expected = sum(rows_by_source.values())
        actual_rows = written.metadata.num_rows
        actual_schema = written.schema_arrow
        written.close()
        if actual_rows != total_expected:
            raise Stage1Error(
                f"normalized Parquet has {actual_rows} rows, expected {total_expected}"
            )
        if actual_schema != NORM_SCHEMA:
            raise Stage1Error("normalized Parquet schema does not match the Stage 1 contract")
        os.replace(temporary, output_path)
    except BaseException:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
        raise

    report: dict[str, Any] = {
        "stage": 1,
        "split": split,
        "status": "passed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": _hash_payload(
            {
                "split": split,
                "stage_1": settings,
                "stage_0_config_hash": stage0["config_hash"],
                "token_dictionary_sha256": dictionary_sha256,
            }
        ),
        "input_stage_0_config_hash": stage0["config_hash"],
        "token_dictionary": {
            "path": str(dictionary_path),
            "sha256": dictionary_sha256,
            **dictionary_metadata,
        },
        "output": str(output_path),
        "rows": sum(rows_by_source.values()),
        "rows_by_source": rows_by_source,
        "profile_by_source_country": _finish_stats(stats),
        "documented_boundaries": [
            "Address components are heuristic rule-parser outputs, not authoritative postal parses.",
            "Domain hosts are extracted in Stage 1; candidate-S1-vocabulary segmentation is deferred to pair feature generation.",
            "Unknown scripts use anyascii fallback; only Devanagari and Kannada receive explicit Indic transliteration.",
            "State abbreviations are accepted only as complete comma-separated components to reduce false positives.",
        ],
    }
    temporary_report = report_path.with_name(f".{report_path.name}.{uuid.uuid4().hex}.tmp")
    temporary_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    os.replace(temporary_report, report_path)
    return report
