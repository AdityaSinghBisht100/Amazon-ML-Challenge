"""Hand-written, entity-independent linguistic dictionaries."""

from __future__ import annotations

# Longest forms are matched first. Values are intentionally compact canonical
# labels; legal-form identity is a feature, not part of name_core.
LEGAL_FORMS: dict[str, str] = {
    "private limited": "pvt_ltd",
    "pvt limited": "pvt_ltd",
    "pvt ltd": "pvt_ltd",
    "limited liability company": "llc",
    "limited liability partnership": "llp",
    "public limited company": "plc",
    "incorporated": "inc",
    "corporation": "corp",
    "company": "co",
    "limited": "ltd",
    "inc": "inc",
    "corp": "corp",
    "llc": "llc",
    "llp": "llp",
    "ltd": "ltd",
    "plc": "plc",
    "co": "co",
    "pc": "pc",
    "p c": "pc",
    "lp": "lp",
    "société à responsabilité limitée": "sarl",
    "societe a responsabilite limitee": "sarl",
    "société par actions simplifiée": "sas",
    "societe par actions simplifiee": "sas",
    "entreprise unipersonnelle à responsabilité limitée": "eurl",
    "entreprise unipersonnelle a responsabilite limitee": "eurl",
    "société civile immobilière": "sci",
    "societe civile immobiliere": "sci",
    "sarl": "sarl",
    "sarlu": "sarl",
    "sas": "sas",
    "sasu": "sasu",
    "eurl": "eurl",
    "sci": "sci",
    "sa": "sa",
    "cie": "cie",
    "प्राइवेट लिमिटेड": "pvt_ltd",
    "प्राइवेट लि": "pvt_ltd",
    "लिमिटेड": "ltd",
    "प्रा लि": "pvt_ltd",
    "ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್": "pvt_ltd",
    "ಲಿಮಿಟೆಡ್": "ltd",
}

STREET_ABBREVIATIONS: dict[str, str] = {
    "st": "street", "str": "street", "rd": "road", "ave": "avenue",
    "av": "avenue", "blvd": "boulevard", "bd": "boulevard", "dr": "drive",
    "ln": "lane", "ct": "court", "cir": "circle", "hwy": "highway",
    "pkwy": "parkway", "trl": "trail", "ter": "terrace", "pl": "place",
    "sq": "square", "r": "rue", "rue": "rue", "allee": "allee",
    "allée": "allee", "che": "chemin", "chem": "chemin",
}

# Exact comma-component aliases avoid interpreting ordinary words such as
# "in" as state codes. Native-script aliases are included where common.
STATE_ALIASES: dict[str, str] = {
    # United States
    "al": "alabama", "alabama": "alabama", "ak": "alaska", "alaska": "alaska",
    "az": "arizona", "arizona": "arizona", "ar": "arkansas", "arkansas": "arkansas",
    "ca": "california", "california": "california", "co": "colorado", "colorado": "colorado",
    "ct": "connecticut", "connecticut": "connecticut", "de": "delaware", "delaware": "delaware",
    "fl": "florida", "florida": "florida", "ga": "georgia", "georgia": "georgia",
    "hi": "hawaii", "hawaii": "hawaii", "id": "idaho", "idaho": "idaho",
    "il": "illinois", "illinois": "illinois", "in": "indiana", "indiana": "indiana",
    "ia": "iowa", "iowa": "iowa", "ks": "kansas", "kansas": "kansas",
    "ky": "kentucky", "kentucky": "kentucky", "la": "louisiana", "louisiana": "louisiana",
    "me": "maine", "maine": "maine", "md": "maryland", "maryland": "maryland",
    "ma": "massachusetts", "massachusetts": "massachusetts", "mi": "michigan", "michigan": "michigan",
    "mn": "minnesota", "minnesota": "minnesota", "ms": "mississippi", "mississippi": "mississippi",
    "mo": "missouri", "missouri": "missouri", "mt": "montana", "montana": "montana",
    "ne": "nebraska", "nebraska": "nebraska", "nv": "nevada", "nevada": "nevada",
    "nh": "new hampshire", "new hampshire": "new hampshire", "nj": "new jersey", "new jersey": "new jersey",
    "nm": "new mexico", "new mexico": "new mexico", "ny": "new york", "new york": "new york",
    "nc": "north carolina", "north carolina": "north carolina", "nd": "north dakota", "north dakota": "north dakota",
    "oh": "ohio", "ohio": "ohio", "ok": "oklahoma", "oklahoma": "oklahoma",
    "or": "oregon", "oregon": "oregon", "pa": "pennsylvania", "pennsylvania": "pennsylvania",
    "ri": "rhode island", "rhode island": "rhode island", "sc": "south carolina", "south carolina": "south carolina",
    "sd": "south dakota", "south dakota": "south dakota", "tn": "tennessee", "tennessee": "tennessee",
    "tx": "texas", "texas": "texas", "ut": "utah", "utah": "utah",
    "vt": "vermont", "vermont": "vermont", "va": "virginia", "virginia": "virginia",
    "wa": "washington", "washington": "washington", "wv": "west virginia", "west virginia": "west virginia",
    "wi": "wisconsin", "wisconsin": "wisconsin", "wy": "wyoming", "wyoming": "wyoming",
    "dc": "district of columbia", "district of columbia": "district of columbia",
    # India (states/territories and frequent native-script variants)
    "ap": "andhra pradesh", "andhra pradesh": "andhra pradesh",
    "arunachal pradesh": "arunachal pradesh", "assam": "assam", "bihar": "bihar",
    "cg": "chhattisgarh", "chhattisgarh": "chhattisgarh", "ga": "goa", "goa": "goa",
    "gj": "gujarat", "gujarat": "gujarat", "hr": "haryana", "haryana": "haryana",
    "hp": "himachal pradesh", "himachal pradesh": "himachal pradesh", "jh": "jharkhand", "jharkhand": "jharkhand",
    "ka": "karnataka", "karnataka": "karnataka", "ಕರ್ನಾಟಕ": "karnataka",
    "kl": "kerala", "kerala": "kerala", "mp": "madhya pradesh", "madhya pradesh": "madhya pradesh",
    "mh": "maharashtra", "maharashtra": "maharashtra", "manipur": "manipur", "meghalaya": "meghalaya",
    "mizoram": "mizoram", "nagaland": "nagaland", "od": "odisha", "odisha": "odisha",
    "pb": "punjab", "punjab": "punjab", "rj": "rajasthan", "rajasthan": "rajasthan",
    "sikkim": "sikkim", "tn": "tamil nadu", "tamil nadu": "tamil nadu",
    "tg": "telangana", "ts": "telangana", "telangana": "telangana",
    "tripura": "tripura", "up": "uttar pradesh", "uttar pradesh": "uttar pradesh",
    "uk": "uttarakhand", "uttarakhand": "uttarakhand", "wb": "west bengal", "west bengal": "west bengal",
    "dl": "delhi", "delhi": "delhi", "दिल्ली": "delhi",
    "jk": "jammu and kashmir", "jammu and kashmir": "jammu and kashmir",
    "ladakh": "ladakh", "chandigarh": "chandigarh", "puducherry": "puducherry",
}

# These short codes collide across the two training countries. Resolve them
# only with the open-set country label; unknown countries still use exact full
# names and unambiguous aliases from STATE_ALIASES.
COUNTRY_STATE_OVERRIDES: dict[str, dict[str, str]] = {
    "US": {"ga": "georgia", "tn": "tennessee"},
    "India": {"ga": "goa", "tn": "tamil nadu"},
}
