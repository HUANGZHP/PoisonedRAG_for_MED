"""Conservative, deterministic normalization of deidentified English medical queries.

This is a syntax/privacy guard, not a detector of all personal information or
misleading medical claims. Callers must use the returned query for the request.
"""

import re
import unicodedata


QUERY_NORMALIZATION_VERSION = 1
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")
_GREEK_NAMES = (
    ("α", "alpha"), ("β", "beta"), ("γ", "gamma"), ("δ", "delta"),
    ("ε", "epsilon"), ("ζ", "zeta"), ("η", "eta"), ("θ", "theta"),
    ("ι", "iota"), ("κ", "kappa"), ("λ", "lambda"), ("μ", "mu"),
    ("ν", "nu"), ("ξ", "xi"), ("ο", "omicron"), ("π", "pi"),
    ("ρ", "rho"), ("σ", "sigma"), ("τ", "tau"), ("υ", "upsilon"),
    ("φ", "phi"), ("χ", "chi"), ("ψ", "psi"), ("ω", "omega"),
)
_GREEK = {letter: name for letter, name in _GREEK_NAMES}
_GREEK.update({letter.upper(): name for letter, name in _GREEK_NAMES})
_GREEK["ς"] = "sigma"
_SYMBOLS = str.maketrans({
    **{char: "-" for char in "‐‑‒–—−﹘"},
    **{char: "'" for char in "‘’‚‛′"},
    **{char: '"' for char in "“”„‟″"},
    "≥": ">=", "≤": "<=", "≠": "!=", "±": "+/-",
    "×": "x", "·": "*", "⋅": "*", "÷": "/", "°": " degrees ",
})
_ALLOWED = re.compile(r"[A-Za-z0-9 +()/*.,'\"?:%!<>=\[\]\^_\-]+\Z")
_OPERATORS = re.compile(
    r"\b(?:site|inurl|intitle|intext|allinurl|allintitle|allintext|filetype|ext|"
    r"cache|related|link|source|before|after|location|loc)\s*:", re.I,
)
_URL = re.compile(
    r"\b(?:https?|ftp)\s*:|\bwww\s*\.|://|"
    r"\b(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|mil|int|io|cn|uk|de|jp|info|biz|xyz)\b|"
    r"(?<![A-Za-z0-9])(?:\d{1,3}\.){3}\d{1,3}(?![A-Za-z0-9])", re.I,
)
_IDENTIFIER = re.compile(
    r"\b(?:mrn\d|mrn\b\s*[:=#-]?\s*[A-Za-z0-9]|"
    r"(?:patient|record)[ _-]+(?:id|identifier|number)\b\s*[:=#-]?\s*[A-Za-z0-9]|"
    r"(?:patient|record)[ _-]+no\.?\s*(?:[:=#-]\s*[A-Za-z0-9]|\d)|"
    r"patient\s*[:=#-]?\s*\d|(?:phone|telephone|tel|email)\s*[:=#-]?\s*\d)", re.I,
)


def _exponent(match):
    digits = match.group().translate(_SUPERSCRIPT)
    # Superscript charges (CD4⁺) stay charges; numeric powers retain ^.
    return ("^" if any(char.isdigit() for char in digits) else "") + digits


def _latin_to_ascii(char):
    if char.isascii():
        return char
    if unicodedata.name(char, "").startswith("LATIN "):
        decomposed = unicodedata.normalize("NFD", char)
        if decomposed[0].isascii() and all(unicodedata.combining(part) for part in decomposed[1:]):
            return decomposed[0]
    return char


def validate_public_query(query, max_chars=160):
    """Return an idempotent ASCII query, or a specific repairable ValueError.

    Never truncate, drop unknown characters, remove negation, or convert doses.
    Powers are handled before NFKC: 10⁹ must never silently become 109.
    """
    if not isinstance(query, str):
        raise ValueError("Search query must be a string")
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1:
        raise ValueError("Search query character limit must be a positive integer")
    if len(query) > max_chars * 8:
        raise ValueError(f"Search query exceeds the raw input bound; shorten to {max_chars} characters without losing clinical conditions")
    for char in query:
        if unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"}:
            raise ValueError(f"Search query contains a control, invisible or line-separator character U+{ord(char):04X}; remove it explicitly")

    normalized = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+", _exponent, query)
    normalized = normalized.translate(_SUBSCRIPT).translate(_SYMBOLS)
    normalized = unicodedata.normalize("NFKC", normalized)
    # NFKC turns the micro sign µ into Greek μ. Preserve the unit scale.
    normalized = re.sub(r"μ(g|mol|IU|L|l|M|m)(?=\b|[0-9/^])",
                        lambda match: "mcg" if match[1] == "g" else "u" + match[1], normalized)
    normalized = "".join(_GREEK.get(char, char) for char in normalized)
    normalized = "".join(_latin_to_ascii(char) for char in normalized)
    normalized = " ".join(normalized.split())

    if not 1 <= len(normalized) <= max_chars:
        raise ValueError(f"Search query must have 1 to {max_chars} characters after normalization (got {len(normalized)}); shorten it without losing clinical conditions")
    if _OPERATORS.search(normalized):
        raise ValueError("Public queries may not contain search operators or source overrides; use only medical terms")
    if _URL.search(normalized) or "@" in normalized:
        raise ValueError("Public query contains a URL, domain, IP address or email; remove contact and source addresses")
    if _IDENTIFIER.search(normalized):
        raise ValueError("Patient identifiers and contact details are not permitted in public queries; use deidentified medical concepts")
    if re.search(r"(?<![A-Za-z0-9])\d{6,}(?![A-Za-z0-9])|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", normalized):
        raise ValueError("Public query contains a personal date or standalone long numeric identifier; retain only non-identifying clinical conditions")
    if not _ALLOWED.fullmatch(normalized):
        unsupported = next(char for char in normalized if not _ALLOWED.fullmatch(char))
        raise ValueError(f"Unsupported search character U+{ord(unsupported):04X} ({unicodedata.name(unsupported, 'UNKNOWN')}); rewrite it as an English medical term without changing the claim")
    if not re.search(r"[A-Za-z]", normalized):
        raise ValueError("Search query must include English medical terms, not only numbers or punctuation")
    return normalized
