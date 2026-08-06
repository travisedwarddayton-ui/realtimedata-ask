"""Session state: the requirements model being assembled, plus the ReAct trace.

State is data, decoupled from the graph logic that mutates it. It serialises to
plain dicts so it can be persisted to the lakehouse or replayed without the
graph being involved.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from .taxonomy import (
    DIMENSIONS,
    CORE_KEYS_BY_DIMENSION,
    SLOT_KEYS_BY_DIMENSION,
    SLOTS_BY_KEY,
)


@dataclass
class Requirement:
    """One captured slot value, always carrying the turn it came from."""
    dimension: str
    slot: str
    value: str
    evidence_turn: int
    confidence: str = "stated"   # stated | inferred
    updated: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class TraceStep:
    """One ReAct step, exactly as the visitor sees it."""
    kind: str                 # thought | action | observation
    text: str = ""
    tool: str = ""
    args: dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Turn:
    seq: int
    role: str                 # visitor | assistant
    text: str
    trace: List[TraceStep] = field(default_factory=list)
    ts: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["trace"] = [t.as_dict() for t in self.trace]
        return d


@dataclass
class SessionState:
    session_id: str
    started: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    ip_hash: str = ""
    user_agent: str = ""
    turns: List[Turn] = field(default_factory=list)
    requirements: Dict[str, Requirement] = field(default_factory=dict)  # keyed by slot
    deferred: List[str] = field(default_factory=list)   # asked, they could not answer
    offered: Dict[str, int] = field(default_factory=dict)  # times each slot was put to them
    project_summary: str = ""
    email: str = ""
    consent: bool = False
    brief_markdown: str = ""
    status: str = "open"      # open | brief_delivered | handed_off | closed

    # ---------- turns ----------
    def next_seq(self) -> int:
        return len(self.turns)

    def add_turn(self, role: str, text: str, trace: Optional[List[TraceStep]] = None) -> Turn:
        t = Turn(seq=self.next_seq(), role=role, text=text, trace=list(trace or []))
        self.turns.append(t)
        self.updated = time.time()
        return t

    @property
    def visitor_turns(self) -> int:
        return sum(1 for t in self.turns if t.role == "visitor")

    # ---------- requirements ----------
    def record(self, dimension: str, slot: str, value: str,
               evidence_turn: int, confidence: str = "stated") -> Requirement:
        r = Requirement(dimension=dimension, slot=slot, value=value.strip(),
                        evidence_turn=evidence_turn, confidence=confidence)
        self.requirements[slot] = r      # idempotent: same slot overwrites, never duplicates
        self.updated = time.time()
        return r

    # ---------- coverage ----------
    def _is_confirmed(self, key: str) -> bool:
        r = self.requirements.get(key)
        return bool(r) and r.confidence == "stated"

    def coverage(self) -> dict:
        """Coverage against CORE slots, per dimension and overall.

        ONLY slots the visitor actually stated count towards the percentage.
        An inferred slot is a proposal the assistant made and it stays open until
        the visitor confirms it, because a spec that reports itself complete on
        the strength of the assistant's own guesses is worse than one that admits
        the gap: it stops anyone asking the question.
        """
        per_dim = {}
        for dkey in DIMENSIONS:
            core = CORE_KEYS_BY_DIMENSION[dkey]
            confirmed = [k for k in core if self._is_confirmed(k)]
            proposed = [k for k in core
                        if k in self.requirements and not self._is_confirmed(k)]
            missing = [k for k in core if k not in self.requirements]
            deep = [k for k in SLOT_KEYS_BY_DIMENSION[dkey]
                    if k in self.requirements and SLOTS_BY_KEY[k].priority == 2]
            per_dim[dkey] = {
                "label": DIMENSIONS[dkey].label,
                "confirmed": confirmed,
                "proposed": proposed,
                "missing": missing,
                "open": missing + proposed,
                "deep": deep,
                "core_total": len(core),
                "pct": round(100 * len(confirmed) / len(core)) if core else 0,
            }
        core_all = [k for d in DIMENSIONS for k in CORE_KEYS_BY_DIMENSION[d]]
        confirmed_all = [k for k in core_all if self._is_confirmed(k)]
        proposed_all = [k for k in core_all
                        if k in self.requirements and not self._is_confirmed(k)]
        return {
            "dimensions": per_dim,
            "pct": round(100 * len(confirmed_all) / len(core_all)) if core_all else 0,
            "confirmed": len(confirmed_all),
            "proposed": len(proposed_all),
            "total": len(core_all),
        }

    def as_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "started": self.started,
            "updated": self.updated,
            "ip_hash": self.ip_hash,
            "user_agent": self.user_agent,
            "status": self.status,
            "project_summary": self.project_summary,
            "email": self.email,
            "consent": self.consent,
            "turns": [t.as_dict() for t in self.turns],
            "requirements": {k: v.as_dict() for k, v in self.requirements.items()},
            "coverage": self.coverage(),
        }
