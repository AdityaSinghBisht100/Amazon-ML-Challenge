"""Stable Parquet schema emitted by Stage 1."""

import pyarrow as pa

NORM_SCHEMA = pa.schema(
    [
        pa.field("entity_id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("name_raw", pa.string(), nullable=False),
        pa.field("addr_raw", pa.string(), nullable=False),
        pa.field("country", pa.string(), nullable=False),
        pa.field("name_norm", pa.string(), nullable=False),
        pa.field("name_accentless", pa.string(), nullable=False),
        pa.field("name_core", pa.string(), nullable=False),
        pa.field("name_translit", pa.string(), nullable=False),
        pa.field("name_sorted_tokens", pa.string(), nullable=False),
        pa.field("name_nospace", pa.string(), nullable=False),
        pa.field("legal_form", pa.string(), nullable=False),
        pa.field("aliases", pa.list_(pa.string()), nullable=False),
        pa.field("domain_tokens", pa.list_(pa.string()), nullable=False),
        pa.field("metaphone_keys", pa.list_(pa.string()), nullable=False),
        pa.field("addr_norm", pa.string(), nullable=False),
        pa.field("house_no", pa.string(), nullable=False),
        pa.field("street", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("locality", pa.string(), nullable=False),
        pa.field("city", pa.string(), nullable=False),
        pa.field("state_std", pa.string(), nullable=False),
        pa.field("postcode", pa.string(), nullable=False),
        pa.field("script", pa.string(), nullable=False),
    ]
)
