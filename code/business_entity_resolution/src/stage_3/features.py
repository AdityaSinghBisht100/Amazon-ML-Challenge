"""Pure pair-to-numeric feature transformation."""

from __future__ import annotations

import math
from typing import Any

from .similarities import STRING_METRICS, list_overlap, string_metrics

NAME_VARIANTS = (
    "name_raw",
    "name_norm",
    "name_accentless",
    "name_core",
    "name_translit",
    "name_sorted_tokens",
    "name_nospace",
)
ADDRESS_VARIANTS = ("addr_norm", "street", "city", "locality")
EXACT_COMPONENTS = ("house_no", "postcode", "state_std", "unit")
NAME_METRICS = (
    "ratio", "partial_ratio", "token_sort_ratio", "token_set_ratio", "wratio",
    "jaro_winkler", "char3_jaccard", "token_jaccard", "token_containment", "exact",
)
ADDRESS_METRICS = (
    "ratio", "token_set_ratio", "wratio", "jaro_winkler", "char3_jaccard",
    "token_jaccard", "token_containment", "exact",
)
_METRIC_INDEX = {name: index for index, name in enumerate(STRING_METRICS)}


def _feature_names() -> tuple[str, ...]:
    names: list[str] = []
    for variant in NAME_VARIANTS:
        names.extend(f"{variant}_{metric}" for metric in NAME_METRICS)
    for variant in ADDRESS_VARIANTS:
        names.extend(f"{variant}_{metric}" for metric in ADDRESS_METRICS)
    names.extend(
        [
            "alias_max_ratio", "alias_max_token_set", "alias_max_jaro_winkler",
            "alias_max_char3_jaccard", "alias_count_s1", "alias_count_cand",
            "legal_equal", "legal_conflict", "legal_one_missing", "legal_both_missing",
        ]
    )
    for component in EXACT_COMPONENTS:
        names.extend(
            [f"{component}_equal", f"{component}_conflict", f"{component}_one_missing", f"{component}_both_missing"]
        )
    for field in ("domain", "metaphone"):
        names.extend(
            [f"{field}_any_overlap", f"{field}_overlap_count", f"{field}_jaccard", f"{field}_containment"]
        )
    names.extend(
        [
            "name_idf_jaccard", "shared_token_max_idf", "shared_rare_token_count",
            "shared_name_token_count", "name_token_count_s1", "name_token_count_cand",
            "name_frequency_s1", "name_frequency_log1p_s1",
            "name_length_s1", "name_length_cand", "name_length_abs_diff",
            "addr_length_s1", "addr_length_cand", "addr_length_abs_diff",
            "name_empty_s1", "name_empty_cand", "addr_empty_s1", "addr_empty_cand",
            "country_equal", "candidate_is_s2", "candidate_is_s3",
            "blocker_mask", "input_tfidf_score", "input_tfidf_rank", "input_ann_cos", "input_ann_rank",
            "retrieval_score", "retrieval_rank_s1", "candidates_per_s1",
            "retrieval_gap_to_s1_best", "retrieval_margin_to_next_s1_candidate",
            "competing_s1_rank", "competing_s1_count", "retrieval_gap_to_candidate_best",
            "candidate_owner_margin", "blocker_exact_bit", "blocker_tfidf_bit",
            "blocker_ann_bit", "blocker_address_bit", "blocker_count",
        ]
    )
    return tuple(names)


FEATURE_NAMES = _feature_names()


def _component_flags(left: str, right: str) -> list[float]:
    left_present, right_present = bool(left), bool(right)
    return [
        float(left_present and right_present and left == right),
        float(left_present and right_present and left != right),
        float(left_present != right_present),
        float(not left_present and not right_present),
    ]


def _idf_features(left: str, right: str, idf: dict[str, float], rare_threshold: float) -> list[float]:
    a, b = set(left.split()), set(right.split())
    shared, union = a & b, a | b
    numerator = sum(idf.get(token, 1.0) for token in shared)
    denominator = sum(idf.get(token, 1.0) for token in union)
    return [
        numerator / denominator if denominator else 0.0,
        max((idf.get(token, 1.0) for token in shared), default=0.0),
        float(sum(idf.get(token, 1.0) >= rare_threshold for token in shared)),
        float(len(shared)),
        float(len(a)),
        float(len(b)),
    ]


def _alias_features(row: dict[str, Any]) -> list[float]:
    left = [row.get("s1_name_core", ""), *(row.get("s1_aliases") or [])]
    right = [row.get("cand_name_core", ""), *(row.get("cand_aliases") or [])]
    best = [0.0, 0.0, 0.0, 0.0]
    for a in left:
        for b in right:
            metrics = string_metrics(a, b)
            selected = [metrics[0], metrics[3], metrics[5], metrics[6]]
            best = [max(old, new) for old, new in zip(best, selected)]
    return [*best, float(max(0, len(left) - 1)), float(max(0, len(right) - 1))]


def compute_features(
    row: dict[str, Any], idf: dict[str, float], rare_threshold: float
) -> list[float]:
    values: list[float] = []
    for variant in NAME_VARIANTS:
        metrics = string_metrics(row.get(f"s1_{variant}", ""), row.get(f"cand_{variant}", ""))
        values.extend(metrics[_METRIC_INDEX[name]] for name in NAME_METRICS)
    for variant in ADDRESS_VARIANTS:
        metrics = string_metrics(row.get(f"s1_{variant}", ""), row.get(f"cand_{variant}", ""))
        values.extend(metrics[_METRIC_INDEX[name]] for name in ADDRESS_METRICS)
    values.extend(_alias_features(row))

    legal_left, legal_right = row.get("s1_legal_form", ""), row.get("cand_legal_form", "")
    values.extend(_component_flags(legal_left, legal_right))
    for component in EXACT_COMPONENTS:
        values.extend(_component_flags(row.get(f"s1_{component}", ""), row.get(f"cand_{component}", "")))
    values.extend(list_overlap(row.get("s1_domain_tokens"), row.get("cand_domain_tokens")))
    values.extend(list_overlap(row.get("s1_metaphone_keys"), row.get("cand_metaphone_keys")))

    left_core = row.get("s1_name_core", "")
    right_core = row.get("cand_name_core", "")
    values.extend(_idf_features(left_core, right_core, idf, rare_threshold))
    name_frequency = float(row.get("name_frequency_s1") or 0.0)
    values.extend([name_frequency, math.log1p(name_frequency)])
    left_name, right_name = row.get("s1_name_norm", ""), row.get("cand_name_norm", "")
    left_addr, right_addr = row.get("s1_addr_norm", ""), row.get("cand_addr_norm", "")
    values.extend(
        [
            float(len(left_name)), float(len(right_name)), float(abs(len(left_name) - len(right_name))),
            float(len(left_addr)), float(len(right_addr)), float(abs(len(left_addr) - len(right_addr))),
            float(not left_name), float(not right_name), float(not left_addr), float(not right_addr),
            float(row.get("s1_country", "") == row.get("cand_country", "")),
            float(str(row["cand_id"]).startswith("S2-")),
            float(str(row["cand_id"]).startswith("S3-")),
        ]
    )
    mask = int(row.get("blocker_mask") or 0)
    values.extend(
        [
            float(mask), float(row.get("input_tfidf_score") or 0.0),
            float(row.get("input_tfidf_rank") or 0.0),
            float(row.get("input_ann_cos") or 0.0), float(row.get("input_ann_rank") or 0.0),
            float(row.get("retrieval_score") or 0.0), float(row.get("retrieval_rank_s1") or 0.0),
            float(row.get("candidates_per_s1") or 0.0), float(row.get("retrieval_gap_to_s1_best") or 0.0),
            float(row.get("retrieval_margin_to_next_s1_candidate") or 0.0),
            float(row.get("competing_s1_rank") or 0.0), float(row.get("competing_s1_count") or 0.0),
            float(row.get("retrieval_gap_to_candidate_best") or 0.0), float(row.get("candidate_owner_margin") or 0.0),
            float(bool(mask & 1)), float(bool(mask & 2)), float(bool(mask & 4)), float(bool(mask & 8)),
            float(mask.bit_count()),
        ]
    )
    if len(values) != len(FEATURE_NAMES):
        raise AssertionError(f"feature contract mismatch: {len(values)} != {len(FEATURE_NAMES)}")
    return values
