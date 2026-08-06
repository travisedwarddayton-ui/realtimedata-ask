"""HTTP transport for the requirements assistant.

The transport knows nothing about the model or the taxonomy. It authenticates
nothing, because there is nothing to authenticate: it takes anonymous questions
from the public site. What it does do is bound the blast radius, with an origin
allowlist, per client rate limits, a hard input cap, and a concurrency gate in
front of the single GPU behind it.

Streaming is server sent events over POST, consumed by fetch in the browser.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import ratelimit, sessions, store
from .brief import build_brief
from .config import settings
from .corpus import reload_corpus, retriever
from .llm import healthy as llm_healthy
from .mailer import send_brief, valid_email
from .prompts import OPENER
from .react_graph import Emitter, run_turn
from .voice import clean

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("ask.api")

app = FastAPI(title="realtimedata-ask", docs_url=None, redoc_url=None,
              openapi_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=600,
)

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def client_ip(request: Request) -> str:
    fwd = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.on_event("startup")
async def _startup() -> None:
    made = store.ensure_tables() if settings.persist_enabled else []
    log.info("corpus chunks=%d lakehouse_tables_created=%s model=%s",
             len(retriever()), made or "none", settings.llm_model)


# --------------------------------------------------------------------------- #
class StartBody(BaseModel):
    pass


class AskBody(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1)


class BriefBody(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    email: Optional[str] = None
    consent: bool = False


# --------------------------------------------------------------------------- #
@app.get("/healthz")
async def healthz():
    model_up = await llm_healthy()
    return JSONResponse({
        "ok": model_up,
        "model": settings.llm_model,
        "model_reachable": model_up,
        "corpus_chunks": len(retriever()),
        "live_sessions": sessions.live_count(),
        "persist": settings.persist_enabled,
        "email": settings.email_enabled,
    }, status_code=200 if model_up else 503)


@app.post("/reload-corpus")
async def reload_site_corpus(request: Request):
    if client_ip(request) not in ("127.0.0.1", "::1"):
        return JSONResponse({"error": "loopback only"}, status_code=403)
    return {"chunks": reload_corpus()}


@app.post("/session")
async def start_session(request: Request):
    ip = client_ip(request)
    fp = ratelimit.fingerprint(ip)
    ok, retry = ratelimit.sessions.check(fp)
    if not ok:
        return JSONResponse({"error": "rate_limited", "retry_after": retry},
                            status_code=429, headers={"Retry-After": str(retry)})
    s = sessions.new_session(ip_hash=fp, user_agent=request.headers.get("user-agent", ""))
    return {"session_id": s.session_id, "opener": clean(OPENER)}


# --------------------------------------------------------------------------- #
def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n"


@app.post("/ask")
async def ask(body: AskBody, request: Request):
    ip = client_ip(request)
    fp = ratelimit.fingerprint(ip)

    ok, retry = ratelimit.turns.check(fp)
    if not ok:
        return JSONResponse({"error": "rate_limited", "retry_after": retry},
                            status_code=429, headers={"Retry-After": str(retry)})

    session = sessions.get(body.session_id)
    if session is None:
        return JSONResponse({"error": "session_expired"}, status_code=404)
    if session.visitor_turns >= settings.max_turns_per_session:
        return JSONResponse({"error": "session_complete"}, status_code=409)

    message = body.message.strip()[: settings.max_input_chars]
    if not message:
        return JSONResponse({"error": "empty_message"}, status_code=400)

    session.add_turn("visitor", message)
    if not session.project_summary:
        session.project_summary = message[:400]

    async def gen() -> AsyncIterator[str]:
        emitter = Emitter()
        try:
            async with ratelimit.SlotGuard():
                task = asyncio.create_task(run_turn(session, emitter))
                task.add_done_callback(lambda _t: asyncio.ensure_future(emitter.close()))
                while True:
                    try:
                        item = await asyncio.wait_for(emitter.queue.get(), timeout=180)
                    except asyncio.TimeoutError:
                        yield _sse({"type": "error", "message": "timeout"})
                        task.cancel()
                        break
                    if item is None:
                        break
                    yield _sse(item)
                if not task.done():
                    await task
                elif task.exception():
                    log.exception("turn failed", exc_info=task.exception())
                    yield _sse({"type": "error", "message": "turn_failed"})
        except ratelimit.Busy:
            yield _sse({"type": "error", "message": "busy"})
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("ask stream failed")
            yield _sse({"type": "error", "message": "internal"})
        finally:
            yield _sse({
                "type": "done",
                "session_id": session.session_id,
                "coverage": session.coverage(),
            })

    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE_HEADERS)


# --------------------------------------------------------------------------- #
@app.post("/brief")
async def brief(body: BriefBody):
    session = sessions.get(body.session_id)
    if session is None:
        return JSONResponse({"error": "session_expired"}, status_code=404)

    md = build_brief(session)
    if not session.requirements:
        return JSONResponse({"error": "nothing_captured"}, status_code=409)

    session.brief_markdown = md
    session.status = "brief_delivered"

    sent, status = False, "not_requested"
    if body.email:
        addr = body.email.strip()[:254]
        if not valid_email(addr):
            return JSONResponse({"error": "invalid_email"}, status_code=400)
        if not body.consent:
            return JSONResponse({"error": "consent_required"}, status_code=400)
        session.email = addr
        session.consent = True
        from .brief import build_brief as _bb
        from .voice import EMAIL as _E
        sent, status = await asyncio.to_thread(send_brief, addr, _bb(session, _E))

    await asyncio.to_thread(store.save_session, session)
    if body.email:
        import time as _t
        await asyncio.to_thread(store.save_lead, session, md, status,
                                _t.time() if sent else None)

    return {
        "session_id": session.session_id,
        "markdown": md,
        "coverage": session.coverage(),
        "email_status": status,
    }


@app.get("/")
async def root():
    return Response("realtimedata-ask", media_type="text/plain")
