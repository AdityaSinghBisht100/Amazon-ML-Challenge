"""Country-tolerant rule parser for noisy business addresses."""

from __future__ import annotations

import re

from .dictionaries import COUNTRY_STATE_OVERRIDES, STATE_ALIASES, STREET_ABBREVIATIONS
from .text import normalize_text

_UNIT = re.compile(r"\b(?:unit|suite|ste|apt|apartment|pmb|shop|office|#)\s*[-:]?\s*([a-z0-9-]+)\b", re.I)
_HOUSE = re.compile(r"(?<!\w)(\d+[a-z]?(?:[-/]\d+[a-z]?)?)(?!\w)", re.I)
_US_ZIP = re.compile(r"(?<!\d)(\d{5})(?:-\d{4})?(?!\d)")
_INDIA_PIN = re.compile(r"(?<!\d)([1-9]\d{5})(?!\d)")
_FIVE_DIGIT = re.compile(r"(?<!\d)(\d{5})(?!\d)")


def _postcode(value: str, country: str) -> str:
    patterns = {
        "US": (_US_ZIP,),
        "India": (_INDIA_PIN,),
        "France": (_FIVE_DIGIT,),
    }.get(country, (_INDIA_PIN, _FIVE_DIGIT))
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(match.group(1) for match in pattern.finditer(value))
    return matches[-1] if matches else ""


def _expand_street_words(value: str) -> str:
    return " ".join(STREET_ABBREVIATIONS.get(token, token) for token in value.split())


def parse_address(value: str, country: str) -> dict[str, str]:
    raw = value or ""
    normalized = normalize_text(raw, fold_accents=True)
    addr_norm = _expand_street_words(normalized)
    postcode = _postcode(raw, country)
    unit_match = _UNIT.search(raw)
    unit = normalize_text(unit_match.group(1)) if unit_match else ""
    house_match = _HOUSE.search(raw)
    house_no = house_match.group(1).casefold() if house_match else ""

    raw_components = [item.strip() for item in re.split(r"[,;|]+", raw) if item.strip()]
    norm_components = [normalize_text(item, fold_accents=True) for item in raw_components]
    state_std = ""
    state_index = -1
    for index in range(len(norm_components) - 1, -1, -1):
        candidate = re.sub(r"\b\d{5,6}(?:-\d{4})?\b", "", norm_components[index]).strip()
        country_aliases = COUNTRY_STATE_OVERRIDES.get(country, {})
        if candidate in country_aliases or candidate in STATE_ALIASES:
            state_std = country_aliases.get(candidate, STATE_ALIASES.get(candidate, ""))
            state_index = index
            break

    street_index = next(
        (index for index, part in enumerate(raw_components) if _HOUSE.search(part)),
        0 if raw_components else -1,
    )
    street = _expand_street_words(norm_components[street_index]) if street_index >= 0 else ""
    city_candidates = [
        (index, re.sub(r"\b\d{5,6}(?:-\d{4})?\b", "", part).strip())
        for index, part in enumerate(norm_components)
        if index not in {street_index, state_index}
    ]
    city_candidates = [(index, part) for index, part in city_candidates if part]
    city = city_candidates[-1][1] if city_candidates else ""
    locality = " ".join(part for _, part in city_candidates[:-1])
    return {
        "addr_norm": addr_norm,
        "house_no": house_no,
        "street": street,
        "unit": unit,
        "locality": locality,
        "city": city,
        "state_std": state_std,
        "postcode": postcode,
    }
