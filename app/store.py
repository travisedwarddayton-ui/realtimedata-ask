"""Persistence into Deathstar-Lakehouse, tenant `RealtimeData`.

Every write is a merge_insert on a deterministic key, so replaying a session or
re-running the service converges to the same rows instead of duplicating them.
The lakehouse is evidence of what happened in the interview; it is never the
place the service reads its live conversation state from.

Readable columns sit beside coded ones (dimension_label next to dimension,
coverage_detail next to coverage_pct) so the tables are navigable without this
module in hand.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from typing import List, Optional

import lancedb
import pyarrow as pa

from .config import settings
from .state import SessionState
from .taxonomy import DIMENSIONS, SLOTS_BY_KEY

log = logging.getLogger("ask.store")

_lock = threading.Lock()
_db = None

SESSIONS = "ask_sessions"
TURNS = "ask_turns"
REQUIREMENTS = "ask_requirements"
LEADS = "ask_leads"
CONTACTS = "ask_contacts"

SCHEMAS = {
    SESSIONS: pa.schema([
        ("session_id", pa.string()),
        ("started", pa.float64()),
        ("started_iso", pa.string()),
        ("updated", pa.float64()),
        ("ip_hash", pa.string()),
        ("user_agent", pa.string()),
        ("status", pa.string()),
        ("visitor_turns", pa.int32()),
        ("total_turns", pa.int32()),
        ("coverage_pct", pa.int32()),
        ("coverage_detail", pa.string()),
        ("project_summary", pa.string()),
        ("email", pa.string()),
        ("consent", pa.bool_()),
    ]),
    TURNS: pa.schema([
        ("key", pa.string()),
        ("session_id", pa.string()),
        ("seq", pa.int32()),
        ("role", pa.string()),
        ("text", pa.string()),
        ("react_trace", pa.string()),
        ("trace_steps", pa.int32()),
        ("ts", pa.float64()),
        ("ts_iso", pa.string()),
    ]),
    REQUIREMENTS: pa.schema([
        ("key", pa.string()),
        ("session_id", pa.string()),
        ("dimension", pa.string()),
        ("dimension_label", pa.string()),
        ("slot", pa.string()),
        ("slot_label", pa.string()),
        ("priority", pa.int32()),
        ("value", pa.string()),
        ("evidence_turn", pa.int32()),
        ("confidence", pa.string()),
        ("status", pa.string()),
        ("updated", pa.float64()),
    ]),
    LEADS: pa.schema([
        ("session_id", pa.string()),
        ("email", pa.string()),
        ("consent", pa.bool_()),
        ("brief_md", pa.string()),
        ("coverage_pct", pa.int32()),
        ("created", pa.float64()),
        ("created_iso", pa.string()),
        ("sent_at", pa.float64()),
        ("send_status", pa.string()),
    ]),
    CONTACTS: pa.schema([
        ("key", pa.string()),
        ("created", pa.float64()),
        ("created_iso", pa.string()),
        ("name", pa.string()),
        ("email", pa.string()),
        ("organisation", pa.string()),
        ("message", pa.string()),
        ("source", pa.string()),          # the page the enquiry was written on
        ("session_id", pa.string()),      # the interview it came from, when there was one
        ("ip_hash", pa.string()),
        ("user_agent", pa.string()),
        ("status", pa.string()),          # new, or answered once the studio has replied
        ("send_status", pa.string()),     # sent, disabled, or failed:Reason
        ("sent_at", pa.float64()),
    ]),
}

KEYS = {SESSIONS: "session_id", TURNS: "key", REQUIREMENTS: "key", LEADS: "session_id",
        CONTACTS: "key"}


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def db():
    global _db
    with _lock:
        if _db is None:
            os.makedirs(settings.lakehouse_uri, exist_ok=True)
            _db = lancedb.connect(settings.lakehouse_uri)
        return _db


def _table_names(conn) -> List[str]:
    names = conn.list_tables()
    # lancedb 0.34 returns a response object; older returns a plain list.
    return list(getattr(names, "tables", names))


def ensure_tables() -> List[str]:
    """Idempotent. Creating an already-created tenant is a no-op."""
    conn = db()
    have = set(_table_names(conn))
    made = []
    for name, schema in SCHEMAS.items():
        if name not in have:
            conn.create_table(name, schema=schema)
            made.append(name)
    return made


def _upsert(name: str, rows: List[dict]) -> int:
    if not rows:
        return 0
    conn = db()
    if name not in set(_table_names(conn)):
        ensure_tables()
    tbl = conn.open_table(name)
    key = KEYS[name]
    batch = pa.Table.from_pylist(rows, schema=SCHEMAS[name])
    (tbl.merge_insert(key)
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(batch))
    return len(rows)


# --------------------------------------------------------------------------- #
def save_session(session: SessionState) -> None:
    """Full idempotent snapshot of one session. Safe to call after every turn."""
    if not settings.persist_enabled:
        return
    cov = session.coverage()

    _upsert(SESSIONS, [{
        "session_id": session.session_id,
        "started": session.started,
        "started_iso": _iso(session.started),
        "updated": session.updated,
        "ip_hash": session.ip_hash,
        "user_agent": session.user_agent[:300],
        "status": session.status,
        "visitor_turns": session.visitor_turns,
        "total_turns": len(session.turns),
        "coverage_pct": int(cov["pct"]),
        "coverage_detail": json.dumps(cov["dimensions"], separators=(",", ":")),
        "project_summary": session.project_summary,
        "email": session.email,
        "consent": bool(session.consent),
    }])

    _upsert(TURNS, [{
        "key": f"{session.session_id}:{t.seq}",
        "session_id": session.session_id,
        "seq": t.seq,
        "role": t.role,
        "text": t.text,
        "react_trace": json.dumps([s.as_dict() for s in t.trace], separators=(",", ":")),
        "trace_steps": len(t.trace),
        "ts": t.ts,
        "ts_iso": _iso(t.ts),
    } for t in session.turns])

    rows = []
    for slot_key, r in session.requirements.items():
        s = SLOTS_BY_KEY.get(slot_key)
        rows.append({
            "key": f"{session.session_id}:{r.dimension}:{slot_key}",
            "session_id": session.session_id,
            "dimension": r.dimension,
            "dimension_label": DIMENSIONS[r.dimension].label if r.dimension in DIMENSIONS else "",
            "slot": slot_key,
            "slot_label": s.label if s else "",
            "priority": s.priority if s else 0,
            "value": r.value,
            "evidence_turn": r.evidence_turn,
            "confidence": r.confidence,
            # confirmed = the visitor stated it. proposed = the assistant inferred
            # it and it is not yet agreed. Only confirmed counts as an answer.
            "status": "confirmed" if r.confidence == "stated" else "proposed",
            "updated": r.updated,
        })
    # Open core slots are recorded as gaps so a query can see the whole decision,
    # not only the parts the conversation happened to reach.
    for dim, d in cov["dimensions"].items():
        for slot_key in d["missing"]:
            s = SLOTS_BY_KEY.get(slot_key)
            rows.append({
                "key": f"{session.session_id}:{dim}:{slot_key}",
                "session_id": session.session_id,
                "dimension": dim,
                "dimension_label": DIMENSIONS[dim].label,
                "slot": slot_key,
                "slot_label": s.label if s else "",
                "priority": s.priority if s else 0,
                "value": "",
                "evidence_turn": -1,
                "confidence": "",
                "status": "gap",
                "updated": session.updated,
            })
    _upsert(REQUIREMENTS, rows)


def save_lead(session: SessionState, brief_md: str, send_status: str = "pending",
              sent_at: Optional[float] = None) -> None:
    if not settings.persist_enabled:
        return
    now = time.time()
    _upsert(LEADS, [{
        "session_id": session.session_id,
        "email": session.email,
        "consent": bool(session.consent),
        "brief_md": brief_md,
        "coverage_pct": int(session.coverage()["pct"]),
        "created": now,
        "created_iso": _iso(now),
        "sent_at": sent_at or 0.0,
        "send_status": send_status,
    }])


def contact_key(email: str, organisation: str, message: str) -> str:
    """The key is the enquiry itself, so a double click or a retried request
    converges on one row instead of writing the same person twice."""
    raw = f"{email.strip().lower()}|{organisation.strip().lower()}|{message.strip()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def save_contact(name: str, email: str, organisation: str, message: str,
                 source: str, session_id: str, ip_hash: str, user_agent: str,
                 send_status: str = "pending", sent_at: Optional[float] = None) -> str:
    """One enquiry from the contact form. Returns the key, which is also the
    reference the visitor is shown, so a lead can be found from what they saw."""
    key = contact_key(email, organisation, message)
    if not settings.persist_enabled:
        return key
    now = time.time()
    _upsert(CONTACTS, [{
        "key": key,
        "created": now,
        "created_iso": _iso(now),
        "name": name.strip(),
        "email": email.strip(),
        "organisation": organisation.strip(),
        "message": message.strip(),
        "source": source,
        "session_id": session_id or "",
        "ip_hash": ip_hash,
        "user_agent": user_agent[:300],
        "status": "new",
        "send_status": send_status,
        "sent_at": sent_at or 0.0,
    }])
    return key
