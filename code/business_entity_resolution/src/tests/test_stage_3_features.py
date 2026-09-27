from __future__ import annotations

from src.stage_3.features import FEATURE_NAMES, compute_features


def _row() -> dict[str, object]:
    row: dict[str, object] = {
        "cand_id": "S2-1",
        "blocker_mask": 15,
        "input_tfidf_score": 0.9,
        "input_tfidf_rank": 1,
        "input_ann_cos": 0.8,
        "input_ann_rank": 1,
        "retrieval_score": 0.9,
        "retrieval_rank_s1": 1,
        "candidates_per_s1": 2,
        "retrieval_gap_to_s1_best": 0.0,
        "retrieval_margin_to_next_s1_candidate": 0.2,
        "competing_s1_rank": 1,
        "competing_s1_count": 2,
        "retrieval_gap_to_candidate_best": 0.0,
        "candidate_owner_margin": 0.3,
        "name_frequency_s1": 1,
    }
    string_fields = (
        "name_raw", "name_norm", "name_accentless", "name_core", "name_translit",
        "name_sorted_tokens", "name_nospace", "addr_norm", "street", "city", "locality",
        "legal_form", "house_no", "postcode", "state_std", "unit", "country",
    )
    for prefix in ("s1", "cand"):
        for field in string_fields:
            row[f"{prefix}_{field}"] = "acme" if field.startswith("name") else "x"
        row[f"{prefix}_aliases"] = ["acme company"]
        row[f"{prefix}_domain_tokens"] = ["acme"]
        row[f"{prefix}_metaphone_keys"] = ["AKM"]
    return row


def test_feature_contract_is_stable_and_finite() -> None:
    values = compute_features(_row(), {"acme": 9.0}, 8.0)
    assert len(FEATURE_NAMES) == 176
    assert len(values) == len(FEATURE_NAMES)
    assert all(value == value for value in values)
    feature = dict(zip(FEATURE_NAMES, values))
    assert feature["name_core_exact"] == 1.0
    assert feature["postcode_equal"] == 1.0
    assert feature["shared_rare_token_count"] == 1.0
    assert feature["blocker_count"] == 4.0


def test_missing_components_are_not_treated_as_matches() -> None:
    row = _row()
    row["s1_postcode"] = ""
    row["cand_postcode"] = ""
    feature = dict(zip(FEATURE_NAMES, compute_features(row, {}, 8.0)))
    assert feature["postcode_equal"] == 0.0
    assert feature["postcode_both_missing"] == 1.0
