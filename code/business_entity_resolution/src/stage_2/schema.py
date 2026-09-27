"""Stable Stage 2 artifact contracts."""

import pyarrow as pa

EDGE_SCHEMA = pa.schema(
    [
        pa.field("s1_id", pa.string(), nullable=False),
        pa.field("cand_id", pa.string(), nullable=False),
        pa.field("blocker_mask", pa.uint8(), nullable=False),
        pa.field("tfidf_score", pa.float32(), nullable=False),
        pa.field("tfidf_rank", pa.uint16(), nullable=False),
        pa.field("ann_cos", pa.float32(), nullable=False),
        pa.field("ann_rank", pa.uint16(), nullable=False),
    ]
)

PAIR_SCHEMA = pa.schema(
    [
        pa.field("s1_id", pa.string()),
        pa.field("cand_id", pa.string()),
        pa.field("blocker_mask", pa.uint8()),
        pa.field("tfidf_score", pa.float32()),
        pa.field("tfidf_rank", pa.uint16()),
        pa.field("ann_cos", pa.float32()),
        pa.field("ann_rank", pa.uint16()),
        pa.field("blocker_votes", pa.uint8()),
    ]
)
