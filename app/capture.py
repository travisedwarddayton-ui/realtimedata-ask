"""Capture: the node that guarantees a stated requirement is never lost.

Asking one prompt to both extract requirements and decide the next question
produced a reliable failure in testing: the model reasoned well about what to ask
next and simply forgot to record what it had just been told. A requirement given
and not captured is data loss, and no amount of prompt emphasis makes that safe,
so extraction is its own node with one job.

Two things are load bearing here.

The slot name is constrained by the decoder against the taxonomy enum, so a
hallucinated slot cannot be produced at all, and every extracted value still goes
through the same validated record_requirement tool the ReAct loop uses. There is
one writer for requirements, not two.

The prompt shows slot names and one line meanings, NOT the taxonomy's probe text.
Given the probes, the model copied them back as if the visitor had said them,
which is the exact failure mode that turns an interview into an invented spec.
The echo guard below is the second line of defence on the same failure.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Dict, List

from .llm import LLMUnavailable, chat
from .state import SessionState
from .taxonomy import SLOTS, SLOTS_BY_KEY

log = logging.getLogger("ask.capture")

_JUNK = {"", "n/a", "na", "none", "not specified", "unspecified", "unknown",
         "not stated", "tbd", "-", "not mentioned", "not provided", "not applicable"}

MAX_ITEMS = 10
MAX_VALUE_CHARS = 300


def slot_menu() -> str:
    """Keys and labels only. Deliberately excludes probe and why text."""
    lines = []
    for s in SLOTS:
        lines.append(f"{s.key} ({s.dimension}): {s.label}")
    return "\n".join(lines)


def capture_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "thought": {
                "type": "string",
                "maxLength": 400,
                "description": "One or two sentences on what this message revealed.",
            },
            "requirements": {
                "type": "array",
                "maxItems": MAX_ITEMS,
                "items": {
                    "type": "object",
                    "properties": {
                        "slot": {"type": "string", "enum": sorted(SLOTS_BY_KEY)},
                        "value": {"type": "string", "maxLength": MAX_VALUE_CHARS},
                        "confidence": {"type": "string",
                                       "enum": ["stated", "inferred"]},
                    },
                    "required": ["slot", "value", "confidence"],
                },
            },
        },
        "required": ["thought", "requirements"],
    }


SYSTEM = """\
You extract project requirements from what a visitor just said, and nothing else. \
You do not reply to them and you do not ask questions.

SLOTS you may fill:
{menu}

Rules:
- Extract only what THIS message supports. If it supports nothing, return an empty list.
- The value must be built from the visitor's own words. Never write a general definition \
of the slot, and never describe what the slot is for. If you cannot quote them, leave it out.
- confidence "stated" means they said it, in this message or an earlier one. \
confidence "inferred" means it follows from THEIR WORDS and still needs confirming.
- Never supply an answer from your own knowledge of their industry. If you are filling a \
slot with what a business like theirs usually has, rather than with what this visitor \
said, leave it out. A plausible guess recorded as a requirement is the worst outcome here.
- When in doubt between stated and inferred, choose inferred.
- Do not fill a slot with "not specified" or similar. Leave it out.
- Do not re-extract something already recorded unless this message CHANGES it.
- A source of data is not a consumer of it. A consumer reads the output.
- At most {max_items} slots, and keep each value under {max_chars} characters. Be brief; \
a truncated answer is a lost answer.

thought: one or two sentences naming what this message actually revealed. It is shown to \
the visitor, so write it about their project, not about your task. Keep it under 300 \
characters."""


def _already(session: SessionState) -> str:
    if not session.requirements:
        return "nothing recorded yet"
    return "; ".join(f"{k}={r.value}" for k, r in session.requirements.items())


# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower())


def _is_echo(slot: str, value: str) -> bool:
    """True when the value is the taxonomy talking, not the visitor."""
    s = SLOTS_BY_KEY.get(slot)
    if not s:
        return False
    v = " ".join(_norm(value).split())
    if len(v) < 8:
        return False
    for source in (s.probe, s.why, s.label):
        t = " ".join(_norm(source).split())
        if not t:
            continue
        if v in t or t in v:
            return True
        # substantial verbatim overlap of the opening clause
        head = " ".join(v.split()[:8])
        if len(head) >= 20 and head in t:
            return True
    return False


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "than", "then",
    "they", "them", "their", "there", "have", "has", "had", "was", "were", "are",
    "our", "its", "it's", "you", "your", "will", "would", "could", "should",
    "which", "what", "when", "where", "who", "how", "why", "not", "but", "all",
    "any", "some", "such", "only", "also", "must", "need", "needs", "want",
    "wants", "like", "about", "over", "under", "each", "per", "via", "based",
    "using", "used", "use", "including", "include", "etc",
}

INFERRED_MIN_RATIO = 0.35   # inferred values must be mostly THEIR words
STATED_MIN_MATCHES = 1      # a stated value must anchor somewhere in what they said


def _content_words(text: str) -> List[str]:
    words = _norm(text).split()
    return [w for w in words if len(w) >= 4 and w not in _STOPWORDS]


_STEM = 6   # 5 was too blunt: it collided "specialty" with "specific" and let an
            # invented value pass as if the visitor had supplied the word


def _stems(words: List[str]) -> set:
    return {w[:_STEM] for w in words}


def _grounding(value: str, conversation: str) -> tuple:
    """(matches, ratio) of the value's content words that appear in their words."""
    vw = _content_words(value)
    if not vw:
        return 0, 0.0
    said = _stems(_content_words(conversation))
    matches = sum(1 for w in vw if w[:_STEM] in said)
    return matches, matches / len(vw)


def _is_grounded(value: str, confidence: str, conversation: str) -> bool:
    """Reject a value the visitor's own words do not support.

    The failure this stops is specific and was seen repeatedly in testing: from
    one vague sentence the model supplied a whole plausible data estate out of
    industry knowledge, correctly labelled inferred, and it read back as if the
    visitor had said it. An inference has to be an inference FROM THEM.
    """
    matches, ratio = _grounding(value, conversation)
    if confidence == "stated":
        return matches >= STATED_MIN_MATCHES
    return ratio >= INFERRED_MIN_RATIO


def _salvage(raw: str) -> dict:
    """Recover a truncated response. A cut off JSON blob still holds real answers."""
    thought = ""
    m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if m:
        try:
            thought = json.loads(f'"{m.group(1)}"')
        except json.JSONDecodeError:
            thought = m.group(1)
    items = []
    for obj in re.finditer(r"\{[^{}]*\}", raw):
        try:
            v = json.loads(obj.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(v, dict) and "slot" in v and "value" in v:
            items.append(v)
    return {"thought": thought, "requirements": items}


async def extract(session: SessionState, message: str) -> Dict[str, object]:
    """Returns {"thought": str, "requirements": [{slot,value,confidence}, ...]}."""
    context = "\n".join(
        f"{'Visitor' if t.role == 'visitor' else 'Assistant'}: {t.text}"
        for t in session.turns[-6:-1]
    ) or "(this is their first message)"

    msgs = [
        {"role": "system", "content": SYSTEM.format(
            menu=slot_menu(), max_items=MAX_ITEMS, max_chars=MAX_VALUE_CHARS)},
        {"role": "user", "content": (
            f"Conversation so far:\n{context}\n\n"
            f"Already recorded: {_already(session)}\n\n"
            f"Their latest message:\n{message}"
        )},
    ]

    raw = await chat(msgs, temperature=0.1, max_tokens=1600,
                     json_schema=capture_schema(), schema_name="capture")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("capture json truncated, salvaging (%d chars)", len(raw))
        data = _salvage(raw)

    said = " ".join(t.text for t in session.turns if t.role == "visitor")

    out: List[dict] = []
    seen = set()
    for item in (data.get("requirements") or [])[: MAX_ITEMS]:
        if not isinstance(item, dict):
            continue
        slot = str(item.get("slot", "")).strip().lower()
        value = str(item.get("value", "")).strip()[:MAX_VALUE_CHARS]
        conf = str(item.get("confidence", "inferred")).strip().lower()
        conf = conf if conf in ("stated", "inferred") else "inferred"
        if slot not in SLOTS_BY_KEY or slot in seen:
            continue
        if value.lower().strip(" .") in _JUNK:
            continue
        if _is_echo(slot, value):
            log.info("dropped echoed taxonomy text for slot %s", slot)
            continue
        if not _is_grounded(value, conf, said):
            log.info("dropped ungrounded %s value for slot %s", conf, slot)
            continue
        seen.add(slot)
        out.append({"slot": slot, "value": value, "confidence": conf})

    return {"thought": str(data.get("thought", "")).strip()[:400],
            "requirements": out}
