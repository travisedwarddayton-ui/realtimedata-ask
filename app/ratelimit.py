"""Abuse control. One 4090 is the entire serving capacity of this endpoint.

Two independent limits, both per client fingerprint (a salted hash of the IP, so
no raw address is ever held): turns per window and new sessions per window. A
global semaphore caps how many generations hit the model at once; past that,
callers wait briefly and then get a clean busy answer rather than piling onto the
GPU queue.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple

from .config import settings


def fingerprint(ip: str) -> str:
    salt = settings.ip_hash_salt or "realtimedata-ask"
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:32]


class SlidingWindow:
    def __init__(self, limit: int, window_s: int) -> None:
        self.limit = limit
        self.window_s = window_s
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str) -> Tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        now = time.time()
        q = self._hits[key]
        cutoff = now - self.window_s
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= self.limit:
            return False, max(1, int(q[0] + self.window_s - now))
        q.append(now)
        return True, 0

    def sweep(self) -> None:
        cutoff = time.time() - self.window_s
        for key in list(self._hits):
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if not q:
                del self._hits[key]


turns = SlidingWindow(settings.rate_turns_per_window, settings.rate_window_s)
sessions = SlidingWindow(settings.rate_sessions_per_window, settings.rate_window_s)
contacts = SlidingWindow(settings.rate_contacts_per_window, settings.rate_window_s)
generation_slots = asyncio.Semaphore(settings.max_concurrent_generations)


class Busy(RuntimeError):
    """All generation slots are taken."""


class SlotGuard:
    """`async with SlotGuard():` raises Busy instead of queueing without bound."""

    async def __aenter__(self):
        try:
            await asyncio.wait_for(generation_slots.acquire(),
                                   timeout=settings.queue_wait_s)
        except asyncio.TimeoutError as e:
            raise Busy("no generation slot available") from e
        return self

    async def __aexit__(self, *exc):
        generation_slots.release()
        return False
