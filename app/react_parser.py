"""Incremental parser for the ReAct wire format the model emits.

    THOUGHT: <reasoning>
    ACTION: <tool name>
    ACTION_INPUT: {"json": "args"}

or

    THOUGHT: <reasoning>
    FINAL: <message for the visitor>

Parsing is incremental so THOUGHT and FINAL text can be streamed to the browser
as it is generated -- the visible thinking is the product here, not a log written
after the fact. A short tail of the live section is withheld from emission so a
marker that arrives split across two chunks is never rendered as content.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

MARKER = re.compile(r"(?mi)^[ \t]*(THOUGHT|ACTION_INPUT|ACTION|FINAL)[ \t]*:[ \t]*")
_HOLDBACK = 16          # len("ACTION_INPUT:") plus slack for leading whitespace
_SECTIONS = ("THOUGHT", "ACTION", "ACTION_INPUT", "FINAL")


@dataclass
class ParseEvent:
    kind: str            # thought_delta | final_delta
    text: str


def _identity(s: str) -> str:
    return s


@dataclass
class ReActStreamParser:
    """`transform` is applied to the WHOLE section body before the unemitted tail
    is sliced off, never to a fragment in isolation. House style substitutions
    such as replacing a spaced em dash need to see the spaces either side, and a
    fragment does not have them. The transform must be prefix stable; the
    holdback covers the boundary where it is not yet."""

    buf: str = ""
    transform: Callable[[str], str] = _identity
    _emitted: dict = field(default_factory=dict)   # section index -> chars already emitted
    _closed: bool = False

    # ------------------------------------------------------------------ #
    def _sections(self) -> List[Tuple[str, int, int]]:
        """(NAME, start, end) spans over self.buf, in order."""
        marks = list(MARKER.finditer(self.buf))
        out = []
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(self.buf)
            out.append((m.group(1).upper(), m.end(), end))
        return out

    def feed(self, chunk: str) -> List[ParseEvent]:
        self.buf += chunk
        return self._drain(final=False)

    def close(self) -> List[ParseEvent]:
        self._closed = True
        return self._drain(final=True)

    def _drain(self, final: bool) -> List[ParseEvent]:
        events: List[ParseEvent] = []
        secs = self._sections()
        for idx, (name, start, end) in enumerate(secs):
            if name not in ("THOUGHT", "FINAL"):
                continue
            body = self.buf[start:end]
            is_live = (idx == len(secs) - 1) and not final
            if is_live:
                body = body[: max(0, len(body) - _HOLDBACK)]
            # rstrip ALWAYS, live or not. Trailing whitespace is the one part of
            # the body a transform can still rewrite once the next character
            # arrives: " goal " becomes " goal, " the moment an em dash lands.
            # Withholding it keeps the emitted prefix immutable, and the space
            # simply arrives at the head of the next delta.
            body = self.transform(body).rstrip()
            already = self._emitted.get(idx, 0)
            if len(body) > already:
                delta = body[already:]
                self._emitted[idx] = len(body)
                events.append(ParseEvent(
                    "thought_delta" if name == "THOUGHT" else "final_delta", delta))
        return events

    # ------------------------------------------------------------------ #
    def section(self, name: str) -> str:
        """Last occurrence of a section, whole text."""
        found = ""
        for n, s, e in self._sections():
            if n == name.upper():
                found = self.buf[s:e].strip()
        return found

    @property
    def thought(self) -> str:
        return self.section("THOUGHT")

    @property
    def final(self) -> str:
        return self.section("FINAL")

    @property
    def action(self) -> str:
        return self.section("ACTION").splitlines()[0].strip().strip("`\"' ") if self.section("ACTION") else ""

    @property
    def action_input(self) -> Optional[dict]:
        raw = self.section("ACTION_INPUT")
        if not raw:
            return None
        return _loads_lenient(raw)

    @property
    def has_action(self) -> bool:
        return bool(self.action)

    @property
    def has_final(self) -> bool:
        return bool(self.final)


def _loads_lenient(raw: str) -> Optional[dict]:
    """Parse the model's JSON argument blob, tolerating fences and trailing prose."""
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s).strip()
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    depth, start = 0, None
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    v = json.loads(s[start:i + 1])
                    return v if isinstance(v, dict) else None
                except json.JSONDecodeError:
                    start = None
    return None
