"""Mine non-Latin-to-Latin token mappings from training links only."""

from __future__ import annotations

import json
import os
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

from .text import extract_legal_form, normalize_text

_MISSING_OWNER = np.iinfo(np.uint32).max


def _numeric_ids(values: pa.Array | pa.ChunkedArray) -> np.ndarray:
    import pyarrow.compute as pc

    suffix = pc.utf8_slice_codeunits(values, start=3)
    return np.asarray(pc.cast(suffix, pa.uint64()))


def _lookup(sorted_ids: np.ndarray, order: np.ndarray, values: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(sorted_ids, values)
    safe = np.minimum(positions, len(sorted_ids) - 1)
    if not bool(np.all((positions < len(sorted_ids)) & (sorted_ids[safe] == values))):
        raise RuntimeError("Stage 0 invariant lost: ground-truth ID is absent")
    return order[positions]


def _contains_target_script(value: str) -> bool:
    return any(0x0900 <= ord(char) <= 0x097F or 0x0C80 <= ord(char) <= 0x0CFF for char in value)


def _core_tokens(value: str) -> list[str]:
    normalized = normalize_text(value)
    core, _ = extract_legal_form(normalized)
    return core.split()


def _build_owner_arrays(interim_dir: Path, gt_path: Path) -> tuple[pa.ChunkedArray, dict[str, np.ndarray]]:
    s1_table = pq.read_table(interim_dir / "train_s1.parquet", columns=["entity_id", "name_raw"])
    s1_ids = _numeric_ids(s1_table["entity_id"])
    s1_order = np.argsort(s1_ids, kind="stable")
    s1_sorted = s1_ids[s1_order]
    indexes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    owners: dict[str, np.ndarray] = {}
    for source in ("S2", "S3"):
        ids = _numeric_ids(pq.read_table(interim_dir / f"train_{source.lower()}.parquet", columns=["entity_id"])["entity_id"])
        order = np.argsort(ids, kind="stable")
        indexes[source] = (ids[order], order)
        owners[source] = np.full(len(ids), _MISSING_OWNER, dtype=np.uint32)

    reader = csv.open_csv(
        gt_path,
        read_options=csv.ReadOptions(block_size=64 * 1024 * 1024),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv.ConvertOptions(
            column_types={"source1_entity_id": pa.string(), "matched_entity_ids": pa.string()},
            strings_can_be_null=False,
        ),
    )
    for batch in reader:
        s1_rows = _lookup(s1_sorted, s1_order, _numeric_ids(batch.column(0)))
        grouped_values: dict[str, list[int]] = {"S2": [], "S3": []}
        grouped_owners: dict[str, list[int]] = {"S2": [], "S3": []}
        for row, raw in enumerate(batch.column(1).to_pylist()):
            for token in (() if not raw else raw.split(",")):
                source = token[:2]
                grouped_values[source].append(int(token[3:]))
                grouped_owners[source].append(int(s1_rows[row]))
        for source in ("S2", "S3"):
            if grouped_values[source]:
                values = np.asarray(grouped_values[source], dtype=np.uint64)
                rows = _lookup(*indexes[source], values)
                owners[source][rows] = np.asarray(grouped_owners[source], dtype=np.uint32)
    return s1_table["name_raw"], owners


def mine_token_dictionary(
    *,
    interim_dir: Path,
    gt_path: Path,
    output_path: Path,
    min_count: int,
    min_confidence: float,
) -> dict[str, Any]:
    """Mine positional token alignments from linked native/Latin name pairs."""
    s1_names, owners = _build_owner_arrays(interim_dir, gt_path)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    examined = aligned_pairs = 0
    for source in ("S2", "S3"):
        offset = 0
        parquet = pq.ParquetFile(interim_dir / f"train_{source.lower()}.parquet")
        for batch in parquet.iter_batches(batch_size=50_000, columns=["name_raw"]):
            names = batch.column(0).to_pylist()
            owner_slice = owners[source][offset:offset + len(names)]
            selected = [
                index for index, (name, owner) in enumerate(zip(names, owner_slice))
                if owner != _MISSING_OWNER and _contains_target_script(name)
            ]
            examined += len(selected)
            if selected:
                reference_names = s1_names.take(
                    pa.array(owner_slice[selected].astype(np.int64))
                ).to_pylist()
                for local_index, reference in zip(selected, reference_names):
                    native_tokens = _core_tokens(names[local_index])
                    latin_tokens = _core_tokens(reference)
                    if len(native_tokens) != len(latin_tokens) or not native_tokens:
                        continue
                    aligned_pairs += 1
                    for native, latin in zip(native_tokens, latin_tokens):
                        if _contains_target_script(native) and latin.isascii():
                            counts[native][latin] += 1
            offset += len(names)

    mapping: dict[str, str] = {}
    ambiguous = 0
    for native, candidates in counts.items():
        latin, support = candidates.most_common(1)[0]
        confidence = support / sum(candidates.values())
        if support >= min_count and confidence >= min_confidence:
            mapping[native] = latin
        else:
            ambiguous += 1
    payload = {
        "metadata": {
            "method": "positional equal-token-count alignment over train ground truth",
            "min_count": min_count,
            "min_confidence": min_confidence,
            "examined_native_script_links": examined,
            "aligned_pairs": aligned_pairs,
            "accepted_tokens": len(mapping),
            "rejected_or_ambiguous_tokens": ambiguous,
        },
        "mapping": dict(sorted(mapping.items())),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
    os.replace(temporary, output_path)
    return payload
