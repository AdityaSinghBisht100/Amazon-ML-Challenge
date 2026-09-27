"""Stage 0: streamed ingestion and data-contract validation."""

from .ingest import Stage0Error, run_stage_0

__all__ = ["Stage0Error", "run_stage_0"]
