from __future__ import annotations

import pytest

from src.stage_1.address import parse_address
from src.stage_1.text import (
    detect_script,
    enrich_name,
    extract_domain_tokens,
    extract_legal_form,
    normalize_text,
    split_aliases,
    transliterate,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("-- Holloway…  Group", "holloway group"),
        ("<< Team École", "team école"),
        ("ＡＣＭＥ＆Sons", "acme and sons"),
        ("  Alpha___Beta  ", "alpha beta"),
        ("Société Générale", "société générale"),
    ],
)
def test_normalize_text_golden(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "core", "form"),
    [
        ("acme private limited", "acme", "pvt_ltd"),
        ("acme corporation", "acme", "corp"),
        ("atelier sarl", "atelier", "sarl"),
        ("maison société par actions simplifiée", "maison", "sas"),
        ("राम मार्केटिंग प्राइवेट लिमिटेड", "राम मार्केटिंग", "pvt_ltd"),
        ("ಇಂಡೋ ಇಂಡಸ್ಟ್ರೀಸ್ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್", "ಇಂಡೋ ಇಂಡಸ್ಟ್ರೀಸ್", "pvt_ltd"),
    ],
)
def test_legal_form_golden(raw: str, core: str, form: str) -> None:
    assert extract_legal_form(normalize_text(raw)) == (core, form)


def test_aliases_and_bracket_tags() -> None:
    primary, aliases = split_aliases("Rizanex f/k/a Clear Consumer Global Inc. [Services]")
    assert primary == "rizanex"
    assert aliases == ["clear consumer global inc", "services"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ANCHORSMARTCOMMUNITIES.COM", ["anchorsmartcommunities"]),
        ("https://www.foo-bar.co.in/path", ["foo", "bar", "co"]),
        ("ordinary business", []),
    ],
)
def test_domain_tokens(raw: str, expected: list[str]) -> None:
    assert extract_domain_tokens(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Acme", "latin"),
        ("राम", "devanagari"),
        ("ಕನ್ನಡ", "kannada"),
        ("Acme राम", "mixed"),
        ("", "empty"),
    ],
)
def test_script_detection(raw: str, expected: str) -> None:
    assert detect_script(raw) == expected


def test_dictionary_precedes_generic_transliteration() -> None:
    assert transliterate("राम मार्केटिंग", {"राम": "ram", "मार्केटिंग": "marketing"}) == "ram marketing"


def test_enriched_name_fields() -> None:
    value = enrich_name("École Alpha SARL", {})
    assert value["name_accentless"] == "ecole alpha sarl"
    assert value["name_core"] == "école alpha"
    assert value["legal_form"] == "sarl"
    assert value["name_nospace"] == "ecolealpha"
    assert value["metaphone_keys"]


@pytest.mark.parametrize(
    ("raw", "country", "expected"),
    [
        ("2621 Cotten Road, Tyler, TX", "US", {"house_no": "2621", "city": "tyler", "state_std": "texas"}),
        ("Virginia, Franklin County, 1129 Antioch Road", "US", {"house_no": "1129", "street": "1129 antioch road"}),
        ("No 10 Enkay Square, Gurugram, HR", "India", {"house_no": "10", "city": "gurugram", "state_std": "haryana"}),
        ("63 R. DE DIEPPE, 76200 Dieppe", "France", {"house_no": "63", "postcode": "76200", "city": "dieppe"}),
        ("Unit 3205, 44 Main St, Atlanta, GA 30303", "US", {"unit": "3205", "postcode": "30303", "state_std": "georgia"}),
        ("MG Road, Panaji, GA 403001", "India", {"postcode": "403001", "state_std": "goa"}),
    ],
)
def test_address_golden(raw: str, country: str, expected: dict[str, str]) -> None:
    actual = parse_address(raw, country)
    for key, value in expected.items():
        assert actual[key] == value
