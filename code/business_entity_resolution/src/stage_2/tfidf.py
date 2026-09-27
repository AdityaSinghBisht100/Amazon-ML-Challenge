"""Country/source-partitioned sparse TF-IDF retrieval."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any, Callable

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn

from .schema import EDGE_SCHEMA


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''").replace("\\", "/")


def _load_partition(
    connection: duckdb.DuckDBPyConnection,
    norm_path: Path,
    country: str,
    source: str,
) -> pa.Table:
    escaped_country = country.replace("'", "''")
    return connection.execute(
        f"""
        SELECT entity_id,
               concat_ws(' ', nullif(name_core, ''), nullif(name_translit, ''),
                         nullif(array_to_string(aliases, ' '), ''),
                         nullif(array_to_string(domain_tokens, ' '), ''),
                         nullif(city, ''), nullif(state_std, ''), nullif(postcode, '')) AS joint_text,
               addr_norm AS address_text,
               state_std
        FROM read_parquet('{_sql_path(norm_path)}')
        WHERE country = '{escaped_country}' AND source = '{source}'
        ORDER BY entity_id
        """
    ).fetch_arrow_table()


def _write_result_rows(
    writer: pq.ParquetWriter,
    query_ids: pa.ChunkedArray,
    candidate_ids: pa.ChunkedArray,
    result: sparse.csr_matrix,
    blocker_mask: int,
) -> int:
    counts = np.diff(result.indptr)
    if not result.nnz:
        return 0
    query_positions = np.repeat(np.arange(result.shape[0], dtype=np.int64), counts)
    ranks = np.concatenate(
        [np.arange(1, count + 1, dtype=np.uint16) for count in counts if count]
    )
    table = pa.Table.from_arrays(
        [
            query_ids.take(pa.array(query_positions)),
            candidate_ids.take(pa.array(result.indices.astype(np.int64, copy=False))),
            pa.array(np.full(result.nnz, blocker_mask, dtype=np.uint8)),
            pa.array(result.data.astype(np.float32, copy=False)),
            pa.array(ranks),
            pa.array(np.zeros(result.nnz, dtype=np.float32)),
            pa.array(np.zeros(result.nnz, dtype=np.uint16)),
        ],
        schema=EDGE_SCHEMA,
    )
    writer.write_table(table, row_group_size=250_000)
    return table.num_rows


def _retrieve_one_field(
    *,
    query_ids: pa.ChunkedArray,
    query_texts: list[str],
    candidate_ids: pa.ChunkedArray,
    candidate_texts: list[str],
    writer: pq.ParquetWriter,
    settings: dict[str, Any],
    text_kind: str,
    blocker_mask: int,
    progress: Callable[[int, int, str], None],
) -> int:
    top_k = int(settings[f"{text_kind}_top_k_per_source"])
    min_score = float(settings[f"{text_kind}_min_score"])
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(int(settings["ngram_min"]), int(settings["ngram_max"])),
        min_df=int(settings["min_df"]),
        max_df=float(settings["max_df"]),
        max_features=int(settings["max_features"]),
        lowercase=False,
        norm="l2",
        sublinear_tf=True,
        dtype=np.float32,
    )
    if not any(text.strip() for text in query_texts) or not any(text.strip() for text in candidate_texts):
        return 0
    try:
        candidate_matrix = vectorizer.fit_transform(candidate_texts).tocsr()
    except ValueError as error:
        if "empty vocabulary" in str(error).lower() or "no terms remain" in str(error).lower():
            return 0
        raise
    candidate_transpose = candidate_matrix.T.tocsr()
    del candidate_matrix
    total_edges = 0
    batch_rows = int(settings["batch_rows"])
    for start in range(0, len(query_texts), batch_rows):
        stop = min(start + batch_rows, len(query_texts))
        query_matrix = vectorizer.transform(query_texts[start:stop]).tocsr()
        result = sp_matmul_topn(
            query_matrix,
            candidate_transpose,
            top_n=top_k,
            threshold=min_score,
            sort=True,
            n_threads=int(settings["threads"]),
        ).tocsr()
        total_edges += _write_result_rows(
            writer, query_ids.slice(start, stop - start), candidate_ids, result, blocker_mask
        )
        progress(stop, len(query_texts), text_kind)
        del query_matrix, result
    del vectorizer, candidate_transpose
    gc.collect()
    return total_edges


def write_tfidf_edges(
    *,
    connection: duckdb.DuckDBPyConnection,
    norm_path: Path,
    output_path: Path,
    countries: list[str],
    settings: dict[str, Any],
    compression: str,
    compression_level: int,
) -> dict[str, int]:
    """Write lexical candidates one bounded source/country partition at a time."""
    writer = pq.ParquetWriter(
        output_path, EDGE_SCHEMA, compression=compression,
        compression_level=compression_level, use_dictionary=True,
    )
    stats = {"name_edges": 0, "address_edges": 0}
    started = time.perf_counter()

    def progress(done: int, total: int, kind: str) -> None:
        elapsed = max(time.perf_counter() - started, 1e-9)
        print(
            f"[Stage 2][TF-IDF] {kind} query rows {done:,}/{total:,} | "
            f"elapsed {elapsed / 60:.1f} min",
            file=sys.stderr, flush=True,
        )

    try:
        for country in countries:
            s1 = _load_partition(connection, norm_path, country, "S1")
            if not s1.num_rows:
                continue
            query_ids = s1["entity_id"]
            joint_queries = s1["joint_text"].to_pylist()
            for source in ("S2", "S3"):
                print(
                    f"[Stage 2][TF-IDF] loading {country}/{source}",
                    file=sys.stderr, flush=True,
                )
                candidates = _load_partition(connection, norm_path, country, source)
                if not candidates.num_rows:
                    continue
                candidate_ids = candidates["entity_id"]
                stats["name_edges"] += _retrieve_one_field(
                    query_ids=query_ids, query_texts=joint_queries,
                    candidate_ids=candidate_ids, candidate_texts=candidates["joint_text"].to_pylist(),
                    writer=writer, settings=settings, text_kind="name", blocker_mask=2,
                    progress=progress,
                )
                s1_states = set(s1["state_std"].to_pylist())
                candidate_states = set(candidates["state_std"].to_pylist())
                for state in sorted(s1_states & candidate_states):
                    s1_mask = pc.equal(s1["state_std"], pa.scalar(state))
                    candidate_mask = pc.equal(candidates["state_std"], pa.scalar(state))
                    s1_group = s1.filter(s1_mask)
                    candidate_group = candidates.filter(candidate_mask)
                    stats["address_edges"] += _retrieve_one_field(
                        query_ids=s1_group["entity_id"],
                        query_texts=s1_group["address_text"].to_pylist(),
                        candidate_ids=candidate_group["entity_id"],
                        candidate_texts=candidate_group["address_text"].to_pylist(),
                        writer=writer, settings=settings, text_kind="address", blocker_mask=8,
                        progress=progress,
                    )
                    del s1_group, candidate_group
                del candidates, candidate_ids
                gc.collect()
            del s1, query_ids, joint_queries
            gc.collect()
    finally:
        writer.close()
    return stats
