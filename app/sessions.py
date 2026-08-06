"""In-process session registry.

Live conversation state lives here; the lakehouse holds the durable record. The
registry is bounded and expires idle sessions so a public endpoint cannot be
grown without limit by opening sessions. Session ids are unguessable, which is
what keeps one visitor's requirements model isolated from another's.
"""

from __future__ import annotations

import secrets
import threading
import time
from typing import Dict, Optional

from .state import SessionState

TTL_S = 60 * 60 * 3
MAX_LIVE = 2000

_lock = threading.Lock()
_sessions: Dict[str, SessionState] = {}


def new_session(ip_hash: str = "", user_agent: str = "") -> SessionState:
    sid = secrets.token_urlsafe(18)
    s = SessionState(session_id=sid, ip_hash=ip_hash, user_agent=user_agent[:300])
    with _lock:
        _evict_locked()
        _sessions[sid] = s
    return s


def get(session_id: str) -> Optional[SessionState]:
    with _lock:
        s = _sessions.get(session_id)
        if s and time.time() - s.updated > TTL_S:
            del _sessions[session_id]
            return None
        return s


def drop(session_id: str) -> None:
    with _lock:
        _sessions.pop(session_id, None)


def live_count() -> int:
    with _lock:
        return len(_sessions)


def _evict_locked() -> None:
    now = time.time()
    for sid in [k for k, v in _sessions.items() if now - v.updated > TTL_S]:
        del _sessions[sid]
    if len(_sessions) >= MAX_LIVE:
        oldest = sorted(_sessions.items(), key=lambda kv: kv[1].updated)
        for sid, _ in oldest[: max(1, len(_sessions) - MAX_LIVE + 1)]:
            del _sessions[sid]
