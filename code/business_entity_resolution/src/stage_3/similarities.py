"""Small, deterministic similarity primitives used by Stage 3."""

from __future__ import annotations

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler


def _ngrams(value: str, width: int = 3) -> set[str]:
    compact = f"  {value}  "
    return {compact[index:index + width] for index in range(len(compact) - width + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def containment(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def common_prefix_ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    common = 0
    for a, b in zip(left, right):
        if a != b:
            break
        common += 1
    return common / max(len(left), len(right))


def length_ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return min(len(left), len(right)) / max(len(left), len(right))


STRING_METRICS = (
    "ratio",
    "partial_ratio",
    "token_sort_ratio",
    "token_set_ratio",
    "wratio",
    "jaro_winkler",
    "char3_jaccard",
    "token_jaccard",
    "token_containment",
    "prefix_ratio",
    "length_ratio",
    "exact",
    "both_present",
)


def string_metrics(left: str, right: str) -> list[float]:
    left = left or ""
    right = right or ""
    both = bool(left and right)
    if not both:
        return [0.0] * (len(STRING_METRICS) - 1) + [0.0]
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    return [
        fuzz.ratio(left, right) / 100.0,
        fuzz.partial_ratio(left, right) / 100.0,
        fuzz.token_sort_ratio(left, right) / 100.0,
        fuzz.token_set_ratio(left, right) / 100.0,
        fuzz.WRatio(left, right) / 100.0,
        JaroWinkler.normalized_similarity(left, right),
        jaccard(_ngrams(left), _ngrams(right)),
        jaccard(left_tokens, right_tokens),
        containment(left_tokens, right_tokens),
        common_prefix_ratio(left, right),
        length_ratio(left, right),
        float(left == right),
        1.0,
    ]


def list_overlap(left: list[str] | None, right: list[str] | None) -> list[float]:
    a = set(left or [])
    b = set(right or [])
    if not a or not b:
        return [0.0, 0.0, 0.0, 0.0]
    overlap = a & b
    return [float(bool(overlap)), float(len(overlap)), jaccard(a, b), containment(a, b)]
