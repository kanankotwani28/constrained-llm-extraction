"""Single source of truth for attribute-name and value normalisation.

Used by preprocessing (deduplicating gold values) and evaluation (normalised match),
so the two can never drift apart.

Value rules (documented in docs/EVALUATION.md):
  1. Unicode NFKC
  2. unify typographic quotes / dashes to ASCII
  3. casefold
  4. collapse all whitespace runs to one space
  5. strip leading/trailing whitespace and the punctuation  . , ; : ! ? ( ) [ ] { } ' " -
Strict matching uses the raw string with only leading/trailing whitespace removed.
"""

from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "′": "'",
                         "″": '"', "–": "-", "—": "-", "−": "-", " ": " "})
_WS = re.compile(r"\s+")
_EDGE_PUNCT = " .,;:!?()[]{}'\"-"


def normalize_value(value: str) -> str:
    v = unicodedata.normalize("NFKC", value).translate(_QUOTES).casefold()
    v = _WS.sub(" ", v)
    return v.strip(_EDGE_PUNCT)


def strict_value(value: str) -> str:
    return value.strip()


def normalize_key(key: str) -> str:
    """Attribute names: NFKC, collapse whitespace, title-preserving (MAVE keys are already canonical)."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", key)).strip()


def dedupe_values(values: list[str]) -> list[str]:
    """Distinct values by normalised form, keeping the first surface form in order."""
    seen, out = set(), []
    for v in values:
        n = normalize_value(v)
        if n and n not in seen:
            seen.add(n)
            out.append(v.strip())
    return out
