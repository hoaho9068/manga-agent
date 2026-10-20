"""
Title matching, shared by the verifier ("is this already read?") and the
evaluation scorer ("is this a hidden favorite?"). Using one rule in both
places means the two can never disagree.

Rule: two titles match if they are equal after normalization, or nearly equal
(rapidfuzz ratio >= FUZZY_THRESHOLD) to absorb small spelling differences.
"""

import re
import unicodedata

from rapidfuzz import fuzz

FUZZY_THRESHOLD = 92  # 0-100. High on purpose: "Solo Leveling: Ragnarok" must NOT match "Solo Leveling".


def normalize(title, strict=False):
    """'Solo Leveling (Book Version)' -> 'solo leveling'.
    strict=True keeps the bracketed part: 'solo leveling book version'."""
    title = unicodedata.normalize("NFKC", title).lower()
    if not strict:
        title = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title)  # drop (...) and [...]
    title = re.sub(r"[^\w\s]", " ", title)                    # punctuation -> space
    return " ".join(title.split())


def titles_match(a, b, strict=False):
    a, b = normalize(a, strict), normalize(b, strict)
    if not a or not b:
        return False
    return a == b or fuzz.ratio(a, b) >= FUZZY_THRESHOLD


def any_title_match(names_a, names_b, strict=False):
    """True if any name in names_a matches any name in names_b."""
    return any(titles_match(a, b, strict) for a in names_a for b in names_b)


def all_names(entry):
    """Main title + alt titles of a summary / reading-list entry."""
    return [entry["title"], *entry.get("alt_titles", [])]
