"""Schemas and naming contracts for Stage 0."""

from __future__ import annotations

import pyarrow as pa

RAW_COLUMNS = ("entity_id", "business_name", "business_address", "country")
GROUND_TRUTH_COLUMNS = ("source1_entity_id", "matched_entity_ids")

RAW_SCHEMA = pa.schema(
    [
        pa.field("entity_id", pa.string(), nullable=False),
        pa.field("business_name", pa.string(), nullable=False),
        pa.field("business_address", pa.string(), nullable=False),
        pa.field("country", pa.string(), nullable=False),
    ]
)

GROUND_TRUTH_SCHEMA = pa.schema(
    [
        pa.field("source1_entity_id", pa.string(), nullable=False),
        pa.field("matched_entity_ids", pa.string(), nullable=False),
    ]
)

PARQUET_SCHEMA = pa.schema(
    [
        pa.field("entity_id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("name_raw", pa.string(), nullable=False),
        pa.field("addr_raw", pa.string(), nullable=False),
        pa.field("country", pa.string(), nullable=False),
    ]
)
