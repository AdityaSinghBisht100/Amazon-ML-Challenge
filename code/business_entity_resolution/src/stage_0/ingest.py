"""Stream raw TSV files to Parquet and enforce the Stage 0 contract."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from .profile import SourceProfiler
from .schema import GROUND_TRUTH_COLUMNS, GROUND_TRUTH_SCHEMA, PARQUET_SCHEMA, RAW_COLUMNS, RAW_SCHEMA


class Stage0Error(RuntimeError):
    """Raised when an input violates a required Stage 0 invariant."""


@dataclass(frozen=True)
class SourceIndex:
    ids: np.ndarray
    country_codes: np.ndarray


def _reader(path: Path, schema: pa.Schema, block_size: int) -> csv.CSVStreamingReader:
    return csv.open_csv(
        path,
        read_options=csv.ReadOptions(block_size=block_size, use_threads=True),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv.ConvertOptions(
            column_types={field.name: field.type for field in schema},
            strings_can_be_null=False,
            include_columns=schema.names,
        ),
    )


def _validate_header(path: Path, expected: Iterable[str]) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        actual = handle.readline().rstrip("\r\n").split("\t")
    expected_list = list(expected)
    if actual != expected_list:
        raise Stage0Error(f"{path}: expected header {expected_list}, found {actual}")


def _id_numbers(ids: pa.Array, prefix: str, path: Path) -> np.ndarray:
    pattern = rf"^{re.escape(prefix)}[0-9]+$"
    valid = np.asarray(pc.match_substring_regex(ids, pattern))
    if not bool(valid.all()):
        first = int(np.flatnonzero(~valid)[0])
        raise Stage0Error(
            f"{path}: entity_id {ids[first].as_py()!r} does not match prefix {prefix!r}"
        )
    suffix = pc.utf8_slice_codeunits(ids, start=len(prefix))
    return np.asarray(pc.cast(suffix, pa.uint64()))


def _country_codes(values: pa.Array, mapping: dict[str, int]) -> np.ndarray:
    raw = np.asarray(values.to_numpy(zero_copy_only=False), dtype=str)
    result = np.empty(len(raw), dtype=np.uint16)
    for country in np.unique(raw):
        if not country.strip():
            raise Stage0Error("country must not be empty")
        code = mapping.setdefault(str(country), len(mapping))
        result[raw == country] = code
    return result


def _ingest_source(
    *,
    path: Path,
    output_path: Path,
    source: str,
    country_mapping: dict[str, int],
    settings: dict[str, Any],
) -> tuple[SourceIndex, dict[str, Any]]:
    _validate_header(path, RAW_COLUMNS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    writer: pq.ParquetWriter | None = None
    id_parts: list[np.ndarray] = []
    country_parts: list[np.ndarray] = []
    profiler = SourceProfiler()
    row_count = 0

    try:
        writer = pq.ParquetWriter(
            temp_path,
            PARQUET_SCHEMA,
            compression=settings["parquet_compression"],
            compression_level=settings.get("parquet_compression_level"),
            use_dictionary=True,
            write_statistics=True,
        )
        for batch in _reader(path, RAW_SCHEMA, settings["batch_size_bytes"]):
            ids = batch.column(batch.schema.get_field_index("entity_id"))
            countries = batch.column(batch.schema.get_field_index("country"))
            id_parts.append(_id_numbers(ids, f"{source}-", path))
            country_parts.append(_country_codes(countries, country_mapping))
            profiler.update(batch)

            table = pa.Table.from_arrays(
                [
                    ids,
                    pa.array([source] * batch.num_rows, type=pa.string()),
                    batch.column(batch.schema.get_field_index("business_name")),
                    batch.column(batch.schema.get_field_index("business_address")),
                    countries,
                ],
                schema=PARQUET_SCHEMA,
            )
            writer.write_table(table, row_group_size=settings["parquet_row_group_size"])
            row_count += batch.num_rows
        writer.close()
        writer = None

        if row_count == 0:
            raise Stage0Error(f"{path}: source file has no data rows")
        ids_all = np.concatenate(id_parts)
        countries_all = np.concatenate(country_parts)
        order = np.argsort(ids_all, kind="stable")
        ids_sorted = ids_all[order]
        if bool(np.any(ids_sorted[1:] == ids_sorted[:-1])):
            duplicate = int(ids_sorted[1:][ids_sorted[1:] == ids_sorted[:-1]][0])
            raise Stage0Error(f"{path}: duplicate entity_id {source}-{duplicate}")
        index = SourceIndex(ids=ids_sorted, country_codes=countries_all[order])
        os.replace(temp_path, output_path)
        return index, {
            "input": str(path),
            "output": str(output_path),
            "rows": row_count,
            "profile_by_country": profiler.finish(),
        }
    except BaseException:
        if writer is not None:
            writer.close()
        temp_path.unlink(missing_ok=True)
        raise


def _positions(index: SourceIndex, values: np.ndarray, label: str) -> np.ndarray:
    positions = np.searchsorted(index.ids, values)
    valid = positions < len(index.ids)
    safe = np.minimum(positions, len(index.ids) - 1)
    valid &= index.ids[safe] == values
    if not bool(valid.all()):
        missing = int(values[int(np.flatnonzero(~valid)[0])])
        raise Stage0Error(f"ground truth references missing ID {label}-{missing}")
    return positions


def _validate_gt_group(
    values: list[int],
    owner_countries: list[int],
    index: SourceIndex,
    used: np.ndarray,
    label: str,
) -> int:
    if not values:
        return 0
    array = np.asarray(values, dtype=np.uint64)
    positions = _positions(index, array, label)
    unique_positions, counts = np.unique(positions, return_counts=True)
    if bool(np.any(counts > 1)) or bool(np.any(used[unique_positions])):
        repeated_pos = int(unique_positions[np.flatnonzero((counts > 1) | used[unique_positions])[0]])
        raise Stage0Error(
            f"ground truth violates one-owner constraint for {label}-{int(index.ids[repeated_pos])}"
        )
    used[unique_positions] = True
    owner = np.asarray(owner_countries, dtype=np.uint16)
    return int(np.count_nonzero(index.country_codes[positions] != owner))


def _validate_ground_truth(
    path: Path,
    indexes: dict[str, SourceIndex],
    block_size: int,
) -> dict[str, Any]:
    _validate_header(path, GROUND_TRUTH_COLUMNS)
    seen_s1 = np.zeros(len(indexes["S1"].ids), dtype=bool)
    used_s2 = np.zeros(len(indexes["S2"].ids), dtype=bool)
    used_s3 = np.zeros(len(indexes["S3"].ids), dtype=bool)
    rows = links = cross_country = singleton_rows = 0

    for batch in _reader(path, GROUND_TRUTH_SCHEMA, block_size):
        s1_strings = batch.column(0)
        s1_values = _id_numbers(s1_strings, "S1-", path)
        s1_positions = _positions(indexes["S1"], s1_values, "S1")
        unique_s1, counts = np.unique(s1_positions, return_counts=True)
        if bool(np.any(counts > 1)) or bool(np.any(seen_s1[unique_s1])):
            raise Stage0Error("ground truth contains a duplicate source1_entity_id row")
        seen_s1[unique_s1] = True
        owner_country = indexes["S1"].country_codes[s1_positions]

        s2_values: list[int] = []
        s2_owners: list[int] = []
        s3_values: list[int] = []
        s3_owners: list[int] = []
        matched_strings = batch.column(1).to_pylist()
        for row_index, raw in enumerate(matched_strings):
            tokens = [] if not raw.strip() else raw.split(",")
            if not tokens:
                singleton_rows += 1
            if len(tokens) != len(set(tokens)):
                raise Stage0Error(
                    f"ground truth row {rows + row_index + 2} repeats a matched entity ID"
                )
            for token in tokens:
                if re.fullmatch(r"S2-[0-9]+", token):
                    s2_values.append(int(token[3:]))
                    s2_owners.append(int(owner_country[row_index]))
                elif re.fullmatch(r"S3-[0-9]+", token):
                    s3_values.append(int(token[3:]))
                    s3_owners.append(int(owner_country[row_index]))
                else:
                    raise Stage0Error(
                        f"ground truth row {rows + row_index + 2} has invalid matched ID {token!r}"
                    )
        cross_country += _validate_gt_group(
            s2_values, s2_owners, indexes["S2"], used_s2, "S2"
        )
        cross_country += _validate_gt_group(
            s3_values, s3_owners, indexes["S3"], used_s3, "S3"
        )
        links += len(s2_values) + len(s3_values)
        rows += batch.num_rows

    missing_s1_rows = int(np.count_nonzero(~seen_s1))
    if missing_s1_rows:
        raise Stage0Error(
            f"ground truth is missing {missing_s1_rows} Source 1 entities"
        )
    return {
        "rows": rows,
        "links": links,
        "unique_linked_ids": int(used_s2.sum() + used_s3.sum()),
        "singleton_rows": singleton_rows,
        "cross_country_links": cross_country,
        "country_partition_safe": cross_country == 0,
    }


def _config_hash(split: str, dataset_dir: Path, settings: dict[str, Any]) -> str:
    payload = json.dumps(
        {"split": split, "dataset_dir": str(dataset_dir.resolve()), "stage_0": settings},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_stage_0(
    *,
    split: str,
    dataset_dir: Path,
    interim_dir: Path,
    settings: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage 0 for one split and return its machine-readable report."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    split_dir = dataset_dir / split
    source_paths = {
        source: split_dir / f"{split}_source{number}.tsv"
        for number, source in enumerate(("S1", "S2", "S3"), start=1)
    }
    for path in source_paths.values():
        if not path.is_file():
            raise Stage0Error(f"missing input file: {path}")

    interim_dir.mkdir(parents=True, exist_ok=True)
    report_path = interim_dir / f"stage_0_{split}_report.json"
    outputs = {
        source: interim_dir / f"{split}_{source.lower()}.parquet" for source in source_paths
    }
    existing = [path for path in [*outputs.values(), report_path] if path.exists()]
    if existing and not force:
        names = ", ".join(str(path) for path in existing)
        raise Stage0Error(f"Stage 0 outputs already exist ({names}); pass --force to replace")

    mapping: dict[str, int] = {}
    indexes: dict[str, SourceIndex] = {}
    source_reports: dict[str, Any] = {}
    for source, path in source_paths.items():
        indexes[source], source_reports[source] = _ingest_source(
            path=path,
            output_path=outputs[source],
            source=source,
            country_mapping=mapping,
            settings=settings,
        )

    report: dict[str, Any] = {
        "stage": 0,
        "split": split,
        "status": "passed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": _config_hash(split, dataset_dir, settings),
        "countries": sorted(mapping),
        "sources": source_reports,
    }
    if split == "train":
        gt_path = split_dir / "train_ground_truth.tsv"
        if not gt_path.is_file():
            raise Stage0Error(f"missing input file: {gt_path}")
        report["ground_truth"] = _validate_ground_truth(
            gt_path, indexes, settings["batch_size_bytes"]
        )

    temp_report = report_path.with_name(f".{report_path.name}.{uuid.uuid4().hex}.tmp")
    temp_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp_report, report_path)
    return report
