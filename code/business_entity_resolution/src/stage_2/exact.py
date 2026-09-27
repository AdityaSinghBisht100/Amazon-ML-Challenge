"""Disk-backed deterministic key blockers."""

from __future__ import annotations

from pathlib import Path

import duckdb


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''").replace("\\", "/")


def write_exact_edges(
    connection: duckdb.DuckDBPyConnection,
    norm_path: Path,
    output_path: Path,
    max_block_size: int,
) -> None:
    """Create exact/name/phonetic/address candidates without materializing joins in RAM."""
    norm = _sql_path(norm_path)
    output = _sql_path(output_path)
    query = f"""
        COPY (
            WITH records AS (
                SELECT entity_id, source, country, name_core, name_nospace,
                       addr_norm, house_no, street, city, state_std, postcode,
                       metaphone_keys
                FROM read_parquet('{norm}')
            ), base_keys AS (
                SELECT entity_id, source, country,
                       'NC|' || name_core AS block_key, 1::UTINYINT AS blocker_mask,
                       1.0::FLOAT AS score
                FROM records WHERE length(name_core) >= 4
                UNION ALL
                SELECT entity_id, source, country,
                       'NN|' || name_nospace, 1::UTINYINT, 0.99::FLOAT
                FROM records WHERE length(name_nospace) >= 5
                UNION ALL
                SELECT entity_id, source, country,
                       'AN|' || addr_norm, 9::UTINYINT, 1.0::FLOAT
                FROM records WHERE length(addr_norm) >= 8
                UNION ALL
                SELECT entity_id, source, country,
                       'HC|' || house_no || '|' || street || '|' || city,
                       9::UTINYINT, 0.99::FLOAT
                FROM records
                WHERE house_no <> '' AND street <> '' AND city <> ''
                UNION ALL
                SELECT entity_id, source, country,
                       'PN|' || postcode || '|' || token,
                       1::UTINYINT, 0.96::FLOAT
                FROM records, UNNEST(string_split(name_core, ' ')) AS value(token)
                WHERE postcode <> '' AND length(token) >= 4
                UNION ALL
                SELECT entity_id, source, country,
                       'MP|' || state_std || '|' || metaphone,
                       1::UTINYINT, 0.94::FLOAT
                FROM records, UNNEST(metaphone_keys) AS value(metaphone)
                WHERE state_std <> '' AND metaphone <> ''
            ), candidate_keys AS (
                SELECT * FROM base_keys WHERE source IN ('S2', 'S3')
            ), safe_keys AS (
                SELECT country, block_key, blocker_mask,
                       max(score) AS score, count(*) AS block_size
                FROM candidate_keys
                GROUP BY country, block_key, blocker_mask
                HAVING count(*) <= {int(max_block_size)}
            ), s1_keys AS (
                SELECT * FROM base_keys WHERE source = 'S1'
            )
            SELECT DISTINCT s.entity_id AS s1_id, c.entity_id AS cand_id,
                   k.blocker_mask,
                   0.0::FLOAT AS tfidf_score,
                   0::USMALLINT AS tfidf_rank,
                   0.0::FLOAT AS ann_cos,
                   0::USMALLINT AS ann_rank
            FROM s1_keys s
            JOIN safe_keys k USING (country, block_key, blocker_mask)
            JOIN candidate_keys c USING (country, block_key, blocker_mask)
            WHERE s.entity_id <> c.entity_id
        ) TO '{output}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    connection.execute(query)
