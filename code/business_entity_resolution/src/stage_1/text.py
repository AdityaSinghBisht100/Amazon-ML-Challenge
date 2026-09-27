"""Unicode-safe name normalization, aliases, domains and phonetics."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import jellyfish
from anyascii import anyascii
from indic_transliteration import sanscript

from .dictionaries import LEGAL_FORMS

_LEADING_JUNK = re.compile(r"^\s*(?:--+|<<+|>>+|[|:;,_]+)\s*")
_SPACE = re.compile(r"\s+")
_ALIAS_MARKER = re.compile(
    r"\s+(?:f\s*/?\s*k\s*/?\s*a|d\s*/?\s*b\s*/?\s*a|aka|formerly)\s+",
    re.IGNORECASE,
)
_BRACKET = re.compile(r"[\[({<]([^\])}>]{1,100})[\])}>]")
_DOMAIN = re.compile(
    r"(?i)(?:https?://)?(?:www\.)?([a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*)\.(com|in|fr|net|org|co|io|biz)\b"
)


def normalize_text(value: str, *, fold_accents: bool = False) -> str:
    value = unicodedata.normalize("NFKC", value or "").casefold()
    value = _LEADING_JUNK.sub("", value)
    value = value.replace("&", " and ")
    if fold_accents:
        value = "".join(
            char for char in unicodedata.normalize("NFKD", value)
            if unicodedata.category(char) != "Mn"
        )
    # Python regex ``\w`` excludes Indic combining vowel signs and viramas.
    # Keep Unicode letters, marks and numbers explicitly so native-script words
    # remain intact; everything else is a separator.
    value = "".join(
        char if unicodedata.category(char)[0] in {"L", "M", "N"} else " "
        for char in value.replace("_", " ")
    )
    return _SPACE.sub(" ", value).strip()


def detect_script(value: str) -> str:
    scripts: set[str] = set()
    for char in value:
        code = ord(char)
        if 0x0900 <= code <= 0x097F:
            scripts.add("devanagari")
        elif 0x0C80 <= code <= 0x0CFF:
            scripts.add("kannada")
        elif char.isalpha() and ("LATIN" in unicodedata.name(char, "")):
            scripts.add("latin")
        elif char.isalpha():
            scripts.add("other")
    if not scripts:
        return "empty" if not value.strip() else "other"
    return next(iter(scripts)) if len(scripts) == 1 else "mixed"


def split_aliases(value: str) -> tuple[str, list[str]]:
    bracket_aliases = [normalize_text(item) for item in _BRACKET.findall(value)]
    without_brackets = _BRACKET.sub(" ", value)
    parts = [normalize_text(item) for item in _ALIAS_MARKER.split(without_brackets)]
    parts = [part for part in parts if part]
    primary = parts[0] if parts else normalize_text(value)
    aliases = []
    for item in [*parts[1:], *bracket_aliases]:
        if item and item != primary and item not in aliases:
            aliases.append(item)
    return primary, aliases


_LEGAL_PATTERNS = sorted(
    ((tuple(normalize_text(key).split()), value) for key, value in LEGAL_FORMS.items()),
    key=lambda item: len(item[0]), reverse=True,
)


def extract_legal_form(value: str) -> tuple[str, str]:
    tokens = value.split()
    forms: list[str] = []
    keep = [True] * len(tokens)
    for phrase, canonical in _LEGAL_PATTERNS:
        width = len(phrase)
        for start in range(0, len(tokens) - width + 1):
            if all(keep[start:start + width]) and tuple(tokens[start:start + width]) == phrase:
                keep[start:start + width] = [False] * width
                if canonical not in forms:
                    forms.append(canonical)
    core = " ".join(token for token, retained in zip(tokens, keep) if retained)
    return core.strip(), "+".join(forms)


def extract_domain_tokens(value: str) -> list[str]:
    result: list[str] = []
    for match in _DOMAIN.finditer(unicodedata.normalize("NFKC", value or "")):
        host = match.group(1).casefold()
        for part in re.split(r"[.\-_]+", host):
            token = normalize_text(part, fold_accents=True).replace(" ", "")
            if token and token not in result:
                result.append(token)
    return result


@lru_cache(maxsize=200_000)
def _fallback_transliterate(token: str) -> str:
    script = detect_script(token)
    try:
        if script == "devanagari":
            token = sanscript.transliterate(token, sanscript.DEVANAGARI, sanscript.IAST)
        elif script == "kannada":
            token = sanscript.transliterate(token, sanscript.KANNADA, sanscript.IAST)
    except (KeyError, ValueError):
        pass
    return normalize_text(anyascii(token), fold_accents=True)


def transliterate(value: str, token_dictionary: dict[str, str]) -> str:
    normalized = normalize_text(value)
    output: list[str] = []
    for token in normalized.split():
        mapped = token_dictionary.get(token)
        output.extend((mapped if mapped is not None else _fallback_transliterate(token)).split())
    return " ".join(output)


def phonetic_keys(value: str) -> list[str]:
    result: list[str] = []
    for token in value.split():
        if not token.isascii() or not any(char.isalpha() for char in token):
            continue
        key = jellyfish.metaphone(token)
        if key and key not in result:
            result.append(key)
    return result


def enrich_name(value: str, token_dictionary: dict[str, str]) -> dict[str, object]:
    name_norm = normalize_text(value)
    primary, aliases = split_aliases(value)
    name_core, legal_form = extract_legal_form(primary)
    script = detect_script(value)
    # The expensive Indic token path is unnecessary for the overwhelmingly
    # common Latin case. anyascii on the whole string also preserves spacing.
    if script in {"latin", "empty"}:
        translit = normalize_text(anyascii(primary), fold_accents=True)
    else:
        translit = transliterate(primary, token_dictionary)
    translit_core, _ = extract_legal_form(translit)
    comparable = translit_core or name_core
    return {
        "name_norm": name_norm,
        "name_accentless": normalize_text(value, fold_accents=True),
        "name_core": name_core,
        "name_translit": translit,
        "name_sorted_tokens": " ".join(sorted(comparable.split())),
        "name_nospace": comparable.replace(" ", ""),
        "legal_form": legal_form,
        "aliases": aliases,
        "domain_tokens": extract_domain_tokens(value),
        "metaphone_keys": phonetic_keys(comparable),
        "script": script,
    }
