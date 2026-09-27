"""Fast, batch-oriented Stage 0 profiling."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

_LATIN = "[A-Za-zÀ-ɏ]"
_DEVANAGARI = "[ऀ-ॿ]"
_KANNADA = "[ಀ-೿]"


class SourceProfiler:
    """Accumulate empty-field and mutually-exclusive script counts."""

    def __init__(self) -> None:
        self._counts: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

    def update(self, batch: pa.RecordBatch) -> None:
        names = batch.column(batch.schema.get_field_index("business_name"))
        addresses = batch.column(batch.schema.get_field_index("business_address"))
        countries = batch.column(batch.schema.get_field_index("country"))

        names_np = np.asarray(names.to_numpy(zero_copy_only=False), dtype=str)
        addresses_np = np.asarray(addresses.to_numpy(zero_copy_only=False), dtype=str)
        country_np = np.asarray(countries.to_numpy(zero_copy_only=False), dtype=str)
        empty_name = np.char.strip(names_np) == ""
        empty_addr = np.char.strip(addresses_np) == ""

        has_latin = np.asarray(pc.match_substring_regex(names, _LATIN))
        has_deva = np.asarray(pc.match_substring_regex(names, _DEVANAGARI))
        has_kannada = np.asarray(pc.match_substring_regex(names, _KANNADA))
        recognized = (
            has_latin.astype(np.int8)
            + has_deva.astype(np.int8)
            + has_kannada.astype(np.int8)
        )
        scripts = np.full(len(names_np), "other", dtype="<U10")
        scripts[empty_name] = "empty"
        scripts[(recognized == 1) & has_latin & ~empty_name] = "latin"
        scripts[(recognized == 1) & has_deva & ~empty_name] = "devanagari"
        scripts[(recognized == 1) & has_kannada & ~empty_name] = "kannada"
        scripts[(recognized > 1) & ~empty_name] = "mixed"

        for country in np.unique(country_np):
            mask = country_np == country
            target = self._counts[str(country)]
            target["rows"] += int(mask.sum())
            target["empty_names"] += int((mask & empty_name).sum())
            target["empty_addresses"] += int((mask & empty_addr).sum())
            for script in ("latin", "devanagari", "kannada", "mixed", "other", "empty"):
                target[f"script_{script}"] += int((mask & (scripts == script)).sum())

    def finish(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for country, raw in sorted(self._counts.items()):
            rows = raw["rows"]
            scripts = {
                name.removeprefix("script_"): value
                for name, value in sorted(raw.items())
                if name.startswith("script_")
            }
            result[country] = {
                "rows": rows,
                "empty_names": raw["empty_names"],
                "empty_name_rate": raw["empty_names"] / rows if rows else 0.0,
                "empty_addresses": raw["empty_addresses"],
                "empty_address_rate": raw["empty_addresses"] / rows if rows else 0.0,
                "name_script_counts": scripts,
                "name_script_rates": {
                    key: value / rows if rows else 0.0 for key, value in scripts.items()
                },
            }
        return result
