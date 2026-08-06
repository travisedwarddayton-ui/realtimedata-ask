"""Single owner of outbound copy rules. Every visitor-facing string passes here.

House rule for anything published under Travis's name: no em dashes, no en
dashes, no vertical bars. Em dashes read as an AI signature. For emailed text the
rule extends to standalone dash characters used as separators or list bullets;
intra-word compound hyphens (real-time, role-based) are explicitly allowed and
are left alone, because removing them would change the words.

Cleaning replaces separators with correct punctuation rather than guessing new
wording. `violations()` is the gate: if it returns anything for text that already
went through `clean()`, that is a bug in clean(), not something to paper over at
the call site.
"""

from __future__ import annotations

import re
from typing import List

PAGE = "page"
EMAIL = "email"

_EM = "—"      # em dash
_EN = "–"      # en dash
_MINUS = "−"   # minus sign
_BAR = "|"

# " word — word "  ->  ", word"   (parenthetical / clause break)
_SPACED_LONG_DASH = re.compile(r"\s*[" + _EM + _EN + _MINUS + r"]\s*")
# " word - word "  ->  ", word"   (email level only; spaced hyphen is a separator)
_SPACED_HYPHEN = re.compile(r"(?<=\S)[ \t]+-[ \t]+(?=\S)")
# leading "- " bullets at line start (email level only)
_BULLET = re.compile(r"(?m)^[ \t]*[-" + _EM + _EN + r"][ \t]+")
_BARS = re.compile(r"\s*\|\s*")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")


def clean_stream(text: str) -> str:
    """House style for text that is still being streamed.

    Applied to a whole section body, never to a fragment: a spaced em dash has to
    be seen with the spaces either side to be replaced by a single comma. Leading
    and trailing whitespace is preserved because in a live section it is load
    bearing, and stripping it glues words across a chunk boundary. Prefix stable,
    which is what lets the caller emit only the newly grown tail.
    """
    if not text:
        return text
    out = _SPACED_LONG_DASH.sub(", ", text)
    for ch in (_EM, _EN, _MINUS):
        out = out.replace(ch, ", ")
    out = _BARS.sub(". ", out)
    return _MULTI_SPACE.sub(" ", out)


def clean(text: str, level: str = PAGE) -> str:
    """Normalise outbound copy. Idempotent: clean(clean(x)) == clean(x)."""
    if not text:
        return text
    out = text.replace("\r\n", "\n")

    # Long dashes become a comma plus space, which is the neutral reading of the
    # separator, parenthetical and clause-break uses all at once.
    out = _SPACED_LONG_DASH.sub(", ", out)
    # A long dash that survived because it was word-adjacent with no spaces.
    for ch in (_EM, _EN, _MINUS):
        out = out.replace(ch, ", ")

    out = _BARS.sub(". ", out)

    if level == EMAIL:
        out = _BULLET.sub("", out)
        out = _SPACED_HYPHEN.sub(", ", out)

    out = _MULTI_SPACE.sub(" ", out)
    out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
    out = re.sub(r",\s*,", ",", out)
    out = re.sub(r",\s*([.;:!?])", r"\1", out)
    out = re.sub(r"(?m)^[ \t]*,[ \t]*", "", out)
    return out.strip()


def violations(text: str, level: str = PAGE) -> List[str]:
    """Gate. Empty list means the text is publishable."""
    bad: List[str] = []
    if not text:
        return bad
    if _EM in text:
        bad.append("em dash")
    if _EN in text:
        bad.append("en dash")
    if _MINUS in text:
        bad.append("minus sign used as punctuation")
    if _BAR in text:
        bad.append("vertical bar")
    if level == EMAIL:
        if _SPACED_HYPHEN.search(text):
            bad.append("spaced hyphen used as a separator")
        if _BULLET.search(text):
            bad.append("dash bullet")
    return bad


def gate(text: str, level: str = PAGE) -> str:
    """clean() then assert. Use on anything leaving the service."""
    out = clean(text, level)
    bad = violations(out, level)
    if bad:
        raise AssertionError(f"outbound copy still violates house style: {', '.join(bad)}")
    return out
