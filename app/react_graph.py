"""The ReAct interview as a genuine LangGraph.

    ingest -> capture -> reason -> (act -> reason)* -> respond -> persist -> END

`capture` extracts requirements from what the visitor just said, under a decoder
constrained to the taxonomy, and records them through the same validated tool the
loop uses. `reason` streams the model's THOUGHT and, when it decides to speak,
its FINAL text. `act` executes exactly one validated tool and feeds the
observation back. The loop is bounded by a step budget; at the budget the model
is told to conclude rather than being cut off mid thought. `reason` also carries
a single bounded repair attempt for the turn where the model answers in plain
prose instead of the ReAct format, because dropping that reply on the floor is
worse than spending one more call on it. Persistence is a node, not a side effect
after the graph, so a completed turn is durable by construction.

Every visible event is pushed to an Emitter, which the transport drains. The
graph knows nothing about SSE and the transport knows nothing about the model.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import StateGraph, END

from .capture import extract
from .config import settings
from .intent import PRACTICE, REQUIREMENTS, classify as classify_intent
from .llm import LLMUnavailable, stream as llm_stream
from .prompts import system_prompt
from .react_parser import ReActStreamParser
from .state import SessionState, TraceStep
from .tools import ToolError, ToolResult, run_tool
from .voice import clean, clean_stream

log = logging.getLogger("ask.graph")

HANDOFF = (
    "My reasoning engine is not reachable right now, so I will not guess at your "
    "requirements. Send the question to {email} and a person will pick it up."
)

REPAIR = (
    "That response did not use the required format, so it was discarded. Reply again "
    "using exactly one of the two shapes: THOUGHT then ACTION and ACTION_INPUT, or "
    "THOUGHT then FINAL. Begin your reply with THOUGHT:"
)


class Emitter:
    """Async sink for the visible event stream."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue = asyncio.Queue()

    async def emit(self, kind: str, **payload: Any) -> None:
        await self.queue.put({"type": kind, **payload})

    async def close(self) -> None:
        await self.queue.put(None)


class GraphState(TypedDict, total=False):
    session: SessionState
    emitter: Emitter
    scratch: List[Dict[str, str]]   # the ReAct transcript for THIS turn
    step: int
    called: List[str]               # tool+args signatures already used this turn
    force_final: bool
    pending_tool: Optional[Dict[str, Any]]
    reply: str
    streamed: bool                  # reply text already went to the browser
    trace: List[TraceStep]
    failed: bool
    intent: str                     # requirements | practice, decided in classify


# --------------------------------------------------------------------------- #
# nodes
# --------------------------------------------------------------------------- #
async def ingest(state: GraphState) -> GraphState:
    return {"scratch": [], "step": 0, "trace": [], "pending_tool": None,
            "called": [], "force_final": False, "failed": False,
            "streamed": False, "reply": ""}


async def classify(state: GraphState) -> GraphState:
    """Decide whether this turn is interview input or a question about us."""
    session: SessionState = state["session"]
    last = next((t.text for t in reversed(session.turns) if t.role == "visitor"), "")
    intent = await classify_intent(session, last)
    if intent == PRACTICE:
        log.info("turn classified as practice question, skipping capture")
    return {"intent": intent}


async def capture(state: GraphState) -> GraphState:
    """Record everything the latest visitor message actually supports."""
    emitter: Emitter = state["emitter"]
    session: SessionState = state["session"]
    trace: List[TraceStep] = list(state.get("trace", []))

    last = next((t.text for t in reversed(session.turns) if t.role == "visitor"), "")
    if not last:
        return {"trace": trace}

    try:
        found = await extract(session, last)
    except LLMUnavailable as e:
        log.warning("capture unavailable: %s", e)
        return {"trace": trace}
    except Exception:
        # Losing capture degrades the interview; killing the turn ends it.
        log.exception("capture failed for session %s", session.session_id)
        return {"trace": trace}

    thought = clean(str(found.get("thought", "")))
    if thought:
        await emitter.emit("thought_start")
        await emitter.emit("thought_delta", text=thought)
        await emitter.emit("thought_end")
        trace.append(TraceStep(kind="thought", text=thought))

    for item in found.get("requirements", []):
        args = {"slot": item["slot"], "value": item["value"],
                "confidence": item["confidence"]}
        await emitter.emit("action", tool="record_requirement", args=args)
        trace.append(TraceStep(kind="action", tool="record_requirement", args=args))
        try:
            observation = clean(run_tool(session, "record_requirement", args).observation)
        except ToolError as e:
            observation = clean(f"Not recorded: {e}")
        await emitter.emit("observation", text=observation)
        trace.append(TraceStep(kind="observation", text=observation))

    if found.get("requirements"):
        await emitter.emit("coverage", data=session.coverage())

    return {"trace": trace}


def _messages(state: GraphState) -> List[Dict[str, str]]:
    session: SessionState = state["session"]
    msgs: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt(session, settings.studio_email)}
    ]
    for t in session.turns:
        msgs.append({"role": "user" if t.role == "visitor" else "assistant",
                     "content": t.text})
    # This turn's ReAct scratchpad rides as an assistant/user alternation so the
    # model sees its own actions and the observations that came back.
    msgs.extend(state.get("scratch", []))
    if state.get("intent") == PRACTICE:
        # They asked about the practice, so answer it. Grounding is not optional:
        # capability_lookup only returns text already published on the site, which
        # is what keeps the answer honest and keeps client work out of it.
        msgs.append({
            "role": "user",
            "content": ("That was a question about Realtime Data itself, not a "
                        "description of something to build. Answer it. Call "
                        "capability_lookup first and say only what comes back, "
                        "citing where on the site it came from. If it returns "
                        "nothing, say plainly that the published site does not "
                        "cover it and offer to put the question to a person. Do "
                        "not record requirements from this turn, and do not ask "
                        "your next interview question until you have answered."),
        })
    if state.get("force_final") or state.get("step", 0) >= settings.max_react_steps:
        msgs.append({
            "role": "user",
            "content": ("Your tool budget for this turn is spent. Respond now with "
                        "THOUGHT then FINAL, using only what you already know. "
                        "Do not call another tool."),
        })
    return msgs


async def _generate(emitter: Emitter,
                    messages: List[Dict[str, str]]) -> Tuple[ReActStreamParser, bool]:
    """Stream one completion, emitting thought and reply deltas as they arrive.

    Returns the parser and whether any reply text reached the browser.
    """
    parser = ReActStreamParser(transform=clean_stream)
    thought_open = False
    final_open = False

    async def handle(events) -> None:
        nonlocal thought_open, final_open
        for ev in events:
            if ev.kind == "thought_delta":
                if not thought_open:
                    await emitter.emit("thought_start")
                    thought_open = True
                await emitter.emit("thought_delta", text=ev.text)
            else:
                if not final_open:
                    await emitter.emit("reply_start")
                    final_open = True
                await emitter.emit("reply_delta", text=ev.text)

    async for piece in llm_stream(messages, stop=["OBSERVATION:"]):
        await handle(parser.feed(piece))
    await handle(parser.close())

    if thought_open:
        await emitter.emit("thought_end")
    if final_open:
        await emitter.emit("reply_end")
    return parser, final_open


async def reason(state: GraphState) -> GraphState:
    emitter: Emitter = state["emitter"]
    trace: List[TraceStep] = list(state.get("trace", []))
    messages = _messages(state)

    try:
        parser, streamed = await _generate(emitter, messages)
        if not parser.has_action and not parser.has_final:
            # The model answered in prose. Spend one repair call rather than
            # discarding a reply the visitor is waiting for.
            log.info("react format miss, repairing")
            parser, streamed = await _generate(
                emitter, messages + [{"role": "user", "content": REPAIR}])
    except LLMUnavailable as e:
        log.warning("llm unavailable: %s", e)
        await emitter.emit("error", message="model_unavailable")
        return {"failed": True, "streamed": False,
                "reply": HANDOFF.format(email=settings.studio_email), "trace": trace}

    thought = clean(parser.thought)
    if thought:
        trace.append(TraceStep(kind="thought", text=thought))

    scratch = list(state.get("scratch", []))

    if parser.has_action and not parser.has_final:
        tool = parser.action
        args = parser.action_input or {}
        await emitter.emit("action", tool=tool, args=args)
        trace.append(TraceStep(kind="action", tool=tool, args=args))
        scratch.append({"role": "assistant",
                        "content": f"THOUGHT: {thought}\nACTION: {tool}\n"
                                   f"ACTION_INPUT: {args}"})
        return {"pending_tool": {"tool": tool, "args": args}, "scratch": scratch,
                "trace": trace, "step": state.get("step", 0) + 1, "streamed": False}

    reply = clean(parser.final)
    if not reply:
        # No FINAL survived even the repair. Salvage whatever prose there was so
        # the visitor gets an answer instead of silence.
        reply = clean(parser.buf.strip())
        streamed = False
    return {"pending_tool": None, "reply": reply, "streamed": streamed,
            "scratch": scratch, "trace": trace, "step": state.get("step", 0)}


async def act(state: GraphState) -> GraphState:
    emitter: Emitter = state["emitter"]
    session: SessionState = state["session"]
    call = state["pending_tool"] or {}
    tool, args = call.get("tool", ""), call.get("args", {})

    # A deterministic tool called twice with the same arguments returns the same
    # answer, so a second call is the model stalling rather than working. Say so
    # in the observation and require it to speak, instead of letting it burn the
    # whole budget rediscovering what it already knows.
    signature = f"{tool}:{sorted((args or {}).items())}"
    called: List[str] = list(state.get("called", []))
    if signature in called and tool != "record_requirement":
        observation = "Same call as before, so the answer has not changed."
        directive = ("Stop calling tools and put your next question to the visitor now.")
        await emitter.emit("observation", text=observation)
        trace = list(state.get("trace", []))
        trace.append(TraceStep(kind="observation", text=observation))
        scratch = list(state.get("scratch", []))
        scratch.append({"role": "user",
                        "content": f"OBSERVATION: {observation} {directive}"})
        return {"scratch": scratch, "trace": trace, "pending_tool": None,
                "called": called, "force_final": True}
    called.append(signature)

    try:
        result = run_tool(session, tool, args)
    except ToolError as e:
        result = ToolResult(f"That call failed: {e}", "Correct it and continue.")
    except Exception as e:                                   # never kill the turn
        log.exception("tool %s blew up", tool)
        result = ToolResult(f"That call failed unexpectedly: {type(e).__name__}.",
                            "Continue without it.")

    # The visitor sees the observation. The model additionally sees the directive.
    observation = clean(result.observation)
    await emitter.emit("observation", text=observation)
    trace = list(state.get("trace", []))
    trace.append(TraceStep(kind="observation", text=observation))
    scratch = list(state.get("scratch", []))
    scratch.append({"role": "user",
                    "content": f"OBSERVATION: {clean(result.for_model)}"})
    if tool == "record_requirement":
        await emitter.emit("coverage", data=session.coverage())
    # On a practice turn the lookup IS the work. Left to itself the model treats
    # the observation as context and goes back to interviewing, which is how the
    # visitor's question got answered with a question about their data volume.
    if state.get("intent") == PRACTICE and tool == "capability_lookup":
        return {"scratch": scratch, "trace": trace, "pending_tool": None,
                "called": called, "force_final": True}
    return {"scratch": scratch, "trace": trace, "pending_tool": None,
            "called": called}


async def respond(state: GraphState) -> GraphState:
    emitter: Emitter = state["emitter"]
    session: SessionState = state["session"]
    reply = (state.get("reply") or "").strip()

    if not reply:
        reply = ("I did not catch that cleanly. Say it again in your own words and I "
                 "will pick it back up.")

    if not state.get("streamed"):
        await emitter.emit("reply_start")
        await emitter.emit("reply_delta", text=reply)
        await emitter.emit("reply_end")

    session.add_turn("assistant", reply, state.get("trace", []))
    await emitter.emit("coverage", data=session.coverage())
    return {"reply": reply}


async def persist(state: GraphState) -> GraphState:
    from . import store           # imported late so the graph loads without lancedb
    session: SessionState = state["session"]
    try:
        await asyncio.to_thread(store.save_session, session)
    except Exception:
        log.exception("persist failed for session %s", session.session_id)
    return {}


def _route_intent(state: GraphState) -> str:
    return "reason" if state.get("intent") == PRACTICE else "capture"


def _route(state: GraphState) -> str:
    if state.get("failed"):
        return "respond"
    if state.get("pending_tool"):
        return "act"
    return "respond"


def build_graph():
    g = StateGraph(GraphState)
    g.add_node("ingest", ingest)
    g.add_node("classify", classify)
    g.add_node("capture", capture)
    g.add_node("reason", reason)
    g.add_node("act", act)
    g.add_node("respond", respond)
    g.add_node("persist", persist)

    g.set_entry_point("ingest")
    g.add_edge("ingest", "classify")
    # A practice question skips extraction entirely rather than being mined for
    # requirements it does not contain.
    g.add_conditional_edges("classify", _route_intent,
                            {"capture": "capture", "reason": "reason"})
    g.add_edge("capture", "reason")
    g.add_conditional_edges("reason", _route, {"act": "act", "respond": "respond"})
    g.add_edge("act", "reason")
    g.add_edge("respond", "persist")
    g.add_edge("persist", END)
    return g.compile()


GRAPH = build_graph()


async def run_turn(session: SessionState, emitter: Emitter) -> str:
    """Execute one visitor turn. The caller drains emitter.queue concurrently."""
    result = await GRAPH.ainvoke(
        {"session": session, "emitter": emitter},
        config={"recursion_limit": 2 * settings.max_react_steps + 10},
    )
    return result.get("reply", "")
