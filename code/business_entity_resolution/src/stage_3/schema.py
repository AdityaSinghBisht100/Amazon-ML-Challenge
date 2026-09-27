"""Feature output schema."""

import pyarrow as pa

from .features import FEATURE_NAMES


def feature_schema(include_label: bool) -> pa.Schema:
    fields = [pa.field("s1_id", pa.string(), nullable=False), pa.field("cand_id", pa.string(), nullable=False)]
    fields.extend(pa.field(name, pa.float32(), nullable=False) for name in FEATURE_NAMES)
    if include_label:
        fields.append(pa.field("label", pa.int8(), nullable=False))
    return pa.schema(fields)
