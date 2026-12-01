"""Text normalisation of model output and of exact-match lookup keys."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Optional


# Typographic characters the small model emits (aggravated by high repeat_penalty) that we
# canonicalize. Applied ONLY to parsed string values — never to the raw JSON envelope, because
# rewriting smart quotes in the envelope corrupts JSON string delimiters and breaks json.loads.
_SMART_QUOTE_MAP = {
    "‘": "'", "’": "'", "‚": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    " ": " ",  # non-breaking space
    # Hyphen-likes -> ASCII. The model retypes "N-glycan" as "N‑glycan" and linkages as
    # "α(2–8)" often enough to matter, and exact-match lookups treat those as different
    # strings: at N05 the glycan falls out of the bGSL exact dict into semantic search, and
    # at N04 the relation is dropped outright because its glycan matches no NER surface.
    "‐": "-",  # U+2010 hyphen
    "‑": "-",  # U+2011 non-breaking hyphen
    "‒": "-",  # U+2012 figure dash
    "–": "-",  # U+2013 en dash
    "—": "-",  # U+2014 em dash
    "−": "-",  # U+2212 minus sign
}
# U+00AD SOFT HYPHEN belongs here rather than in the map above: it is an invisible
# line-break hint, not a hyphen, so it must be deleted rather than folded to "-". Seen in
# the wild as "trig<U+00AD>alactosylated N-glycan", which silently lost the relation at N04.
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"), None)


def _normalize_str(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.translate(_ZERO_WIDTH)
    for bad, good in _SMART_QUOTE_MAP.items():
        s = s.replace(bad, good)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Spelled out rather than transliterated: ontology labels write "alpha-1-antitrypsin" while
# papers write "α-1-antitrypsin", and both sides fold through here so the match stays symmetric.
_GREEK_LETTERS = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta",
    "η": "eta", "θ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu",
    "ν": "nu", "ξ": "xi", "ο": "omicron", "π": "pi", "ρ": "rho", "σ": "sigma", "ς": "sigma",
    "τ": "tau", "υ": "upsilon", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
}


def normalize_lookup_key(s: Optional[str]) -> str:
    """Canonical lowercase key for exact-match ontology dictionaries.

    BOTH sides of an exact lookup must go through this. Model output is normalized on parse, so
    the dictionaries have to be keyed the same way — otherwise the handful of entries that
    themselves contain a typographic hyphen (6 bGSL lexical fields, 5 DOID names) become
    unreachable by exact match.
    """
    # Orthographic folding of a lookup KEY only — exported values keep their original spelling,
    # because _normalize_str leaves all of this alone. Each fold below was measured against every
    # term file (bGSL 908 names, GO 2083, DOID 11885, UBERON 15983) and introduces ZERO
    # collisions, so no two distinct concepts are made indistinguishable. This is spelling
    # normalization, not fuzzy matching: after folding, the comparison is still exact equality.
    #
    # Driven by what the model actually emits (counted over a production run):
    #   U+2011 non-breaking hyphen x76, alpha x24, beta x5, en dash x5, o-diaeresis x2, subscript x1
    #   - hyphen -> space   : "prostate specific antigen" == "Prostate-specific antigen"
    #   - Greek  -> word    : "α-1-antitrypsin" == "alpha-1-antitrypsin"
    #   - accents/subscripts: "Sjögren" == "Sjogren", "H₂O" == "H2O"
    text = _normalize_str(s or "").lower()
    for greek, word in _GREEK_LETTERS.items():
        text = text.replace(greek, word)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text.replace("-", " ")).strip()


def normalize_parsed_strings(obj: Any) -> Any:
    """Recursively normalize string leaves of an ALREADY-PARSED JSON object.

    Must run after json parsing: normalizing the raw text first turns typographic quotes into
    ASCII quotes and corrupts the JSON envelope.
    """
    if isinstance(obj, str):
        return _normalize_str(obj)
    if isinstance(obj, list):
        return [normalize_parsed_strings(v) for v in obj]
    if isinstance(obj, dict):
        return {k: normalize_parsed_strings(v) for k, v in obj.items()}
    return obj
