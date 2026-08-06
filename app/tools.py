"""The ReAct action space.

Every tool is pure with respect to the outside world except for writes into the
SessionState it is handed. Arguments are validated against the taxonomy before
anything is recorded, so a hallucinated slot name is rejected as a visible
observation rather than silently corrupting the requirements model.

A tool returns an observation, which is shown to the visitor verbatim as the
OBSERVE line of the trace, and optionally a directive, which only the model sees.
Observations must therefore read as plain English fact, not JSON and not coaching.
"""

from __future__ import annotations

import os

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Union

from .corpus import retriever
from .state import SessionState
from .taxonomy import (
    DIMENSIONS,
    SLOTS_BY_KEY,
    CORE_KEYS_BY_DIMENSION,
    is_valid_dimension,
    is_valid_slot,
)

@dataclass
class ToolResult:
    """What a tool found, and separately what the loop should do about it.

    `observation` is fact and is shown to the visitor verbatim in the trace.
    `directive` is control instruction for the model only. Keeping them apart is
    what lets the visible trace stay honest without also publishing the coaching
    that keeps a small model on the rails.
    """
    observation: str
    directive: str = ""

    @property
    def for_model(self) -> str:
        return f"{self.observation} {self.directive}".strip()


ToolFn = Callable[[SessionState, dict], Union[str, ToolResult]]


class ToolError(ValueError):
    """Bad tool call. Surfaced to the model as an observation so it can recover."""


# --------------------------------------------------------------------------- #
# coverage_check
# --------------------------------------------------------------------------- #
def coverage_check(state: SessionState, args: dict) -> str:
    dim = (args.get("dimension") or "").strip().lower()
    cov = state.coverage()
    if dim:
        if not is_valid_dimension(dim):
            raise ToolError(
                f"'{dim}' is not a dimension. Valid: {', '.join(DIMENSIONS)}."
            )
        d = cov["dimensions"][dim]
        missing = ", ".join(d["missing"]) if d["missing"] else "none"
        proposed = ", ".join(d["proposed"]) if d["proposed"] else "none"
        return (f"{d['label']}: {len(d['confirmed'])}/{d['core_total']} core slots "
                f"confirmed ({d['pct']}%). Never asked: {missing}. "
                f"Inferred and still needing their confirmation: {proposed}.")
    parts = [f"{k} {v['pct']}%" for k, v in cov["dimensions"].items()]
    open_dims = [k for k, v in cov["dimensions"].items() if v["open"]]
    return (f"Overall {cov['pct']}% confirmed ({cov['confirmed']}/{cov['total']} core "
            f"slots), plus {cov['proposed']} inferred and awaiting confirmation. "
            f"By dimension: {', '.join(parts)}. "
            f"Dimensions with gaps: {', '.join(open_dims) if open_dims else 'none'}.")


# --------------------------------------------------------------------------- #
# record_requirement
# --------------------------------------------------------------------------- #
def record_requirement(state: SessionState, args: dict) -> str:
    slot = (args.get("slot") or "").strip().lower()
    value = (args.get("value") or "").strip()
    confidence = (args.get("confidence") or "stated").strip().lower()

    if not is_valid_slot(slot):
        near = [k for k in SLOTS_BY_KEY if slot and (slot in k or k in slot)]
        hint = f" Did you mean: {', '.join(near[:4])}?" if near else ""
        raise ToolError(f"'{slot}' is not a slot in the taxonomy.{hint}")
    if not value:
        raise ToolError(f"No value given for '{slot}'. Do not record an empty slot.")
    if confidence not in ("stated", "inferred"):
        confidence = "inferred"

    s = SLOTS_BY_KEY[slot]
    existing = state.requirements.get(slot)
    state.record(s.dimension, slot, value, evidence_turn=max(0, state.next_seq() - 1),
                 confidence=confidence)
    d = state.coverage()["dimensions"][s.dimension]
    verb = "Updated" if existing else "Recorded"
    return (f"{verb} {s.dimension}.{slot} ({s.label}) as {confidence}: \"{value[:160]}\". "
            f"{s.dimension} now {d['pct']}%.")


# --------------------------------------------------------------------------- #
# pick_next_slot
# --------------------------------------------------------------------------- #
# How many times one slot may be put to a visitor before it is parked as an open
# question. One means every question is asked once and never repeated, which is
# the softer setting and the one the interview runs at: an unanswered slot is a
# useful gap in the brief, not a thing to extract. Raise it if briefs come back
# too thin.
MAX_OFFERS_PER_SLOT = int(os.getenv("ASK_MAX_OFFERS_PER_SLOT", "1"))


def _ranked_open_slots(state: SessionState, dim: str = "") -> List[str]:
    """Never asked first, then inferred but unconfirmed. Mission and business
    lead because they settle what the data work is even for."""
    order = [dim] if dim else ["mission", "business", "data", "information"]
    cov = state.coverage()["dimensions"]
    never_asked, unconfirmed = [], []
    for d in order:
        never_asked += [k for k in CORE_KEYS_BY_DIMENSION[d] if k in cov[d]["missing"]]
        unconfirmed += [k for k in CORE_KEYS_BY_DIMENSION[d] if k in cov[d]["proposed"]]
    ranked = never_asked + unconfirmed
    # A slot they have already told us they cannot answer stays "missing" forever,
    # so without this it is returned first on every single turn and the visitor is
    # asked the identical question until they leave. Observed 2026-08-06: "I am not
    # sure, I would have to check" was answered with the same question again.
    kept = [k for k in ranked if k not in state.deferred]
    return kept or ranked


def pick_next_slot(state: SessionState, args: dict) -> str:
    dim = (args.get("dimension") or "").strip().lower()
    if dim and not is_valid_dimension(dim):
        raise ToolError(f"'{dim}' is not a dimension. Valid: {', '.join(DIMENSIONS)}.")
    open_slots = _ranked_open_slots(state, dim)
    if not open_slots:
        return ("No core slots left open"
                f"{' in ' + dim if dim else ''}. The brief can be drafted.")

    # Park anything already put to them MAX_OFFERS_PER_SLOT times and still empty. Asking a third
    # time is the behaviour that makes this feel like an interrogation, and it is
    # not safe to leave to instruction: told to defer, the model kept re-asking
    # with different wording instead (observed 2026-08-06 across three prompt
    # revisions). So the tool refuses to offer it rather than asking the model not
    # to. Deterministic, and it cannot regress with a prompt edit.
    while open_slots:
        k = open_slots[0]
        if state.offered.get(k, 0) >= MAX_OFFERS_PER_SLOT and k not in state.requirements:
            if k not in state.deferred:
                state.deferred.append(k)
            open_slots = [s for s in open_slots if s != k]
            continue
        break
    if not open_slots:
        return ("Everything still open has already been put to them twice and parked. "
                "Draft the brief and list those as open questions.")

    k = open_slots[0]
    state.offered[k] = state.offered.get(k, 0) + 1
    s = SLOTS_BY_KEY[k]
    also = ", ".join(open_slots[1:4])
    existing = state.requirements.get(k)
    lead = (f"Highest value open slot is {s.dimension}.{k} ({s.label}). ")
    if existing:
        lead += (f"You inferred \"{existing.value}\" for it, which they have not "
                 f"confirmed. Put that back to them as a question. ")
    else:
        lead += f"Probe: {s.probe} Why it matters: {s.why} "
    if also:
        lead += f"Also still open: {also}."
    # Without the directive the model reliably calls this a second time with the
    # same arguments and reads the same answer back to itself.
    return ToolResult(lead.strip(),
                      "Put this to the visitor now. Do not call another tool first.")


# --------------------------------------------------------------------------- #
# capability_lookup
# --------------------------------------------------------------------------- #
def defer_slot(state: SessionState, args: dict) -> str:
    """They cannot answer this one. Park it and stop asking."""
    k = (args.get("slot") or "").strip()
    if k not in SLOTS_BY_KEY:
        raise ToolError(f"'{k}' is not a slot key.")
    if k not in state.deferred:
        state.deferred.append(k)
    s = SLOTS_BY_KEY[k]
    return ToolResult(
        f"Parked {s.dimension}.{k} ({s.label}). It will be listed as an open question.",
        "Do not ask about that again. Move to a different slot, and tell them it is "
        "fine not to know it yet.")


def capability_lookup(state: SessionState, args: dict) -> str:
    q = (args.get("query") or "").strip()
    if not q:
        raise ToolError("capability_lookup needs a query.")
    hits = retriever().search(q, k=3)
    if not hits:
        return ToolResult(
            "Nothing on the published site covers that.",
            "Say so plainly rather than claiming capability, and offer to put the "
            "question to a person.")
    out = []
    for c in hits:
        body = c.text[:420].rsplit(" ", 1)[0]
        out.append(f"[{c.cite}] {body}")
    return "From the published site: " + " | ".join(out)


# --------------------------------------------------------------------------- #
# draft_brief
# --------------------------------------------------------------------------- #
def draft_brief(state: SessionState, args: dict) -> str:
    cov = state.coverage()
    if not state.requirements:
        raise ToolError("Nothing has been recorded yet. There is no brief to draft.")
    gaps = [k for d in cov["dimensions"].values() for k in d["missing"]]
    proposed = [k for d in cov["dimensions"].values() for k in d["proposed"]]
    state.status = "brief_delivered"
    return ToolResult(
        (f"Brief is assemblable at {cov['pct']}% confirmed coverage "
         f"({cov['confirmed']}/{cov['total']} slots). "
         f"{len(gaps)} slots were never answered: "
         f"{', '.join(gaps) if gaps else 'none'}. "
         f"{len(proposed)} hold an inference rather than their words: "
         f"{', '.join(proposed) if proposed else 'none'}."),
        "List every one of those as an open question or as something to confirm. "
        "Never fill one in with a guess.")


TOOLS: Dict[str, Tuple[ToolFn, str]] = {
    "coverage_check": (
        coverage_check,
        'coverage_check({"dimension":"data"|"information"|"business"|"mission"}) '
        "or coverage_check({}) for all. Reports which core slots are still open.",
    ),
    "record_requirement": (
        record_requirement,
        'record_requirement({"slot":"<slot key>","value":"<what they said>",'
        '"confidence":"stated"|"inferred"}). Capture a requirement the moment it is given.',
    ),
    "pick_next_slot": (
        pick_next_slot,
        'pick_next_slot({"dimension":"<optional>"}). Returns the highest value open slot '
        "and why it matters, so the next question is the expensive one to miss.",
    ),
    "defer_slot": (
        defer_slot,
        'defer_slot({"slot":"<slot key>"}). Use the moment they say they do not know, '
        "are not sure, or would have to check. Parks it as an open question so it is "
        "never asked again.",
    ),
    "capability_lookup": (
        capability_lookup,
        'capability_lookup({"query":"<topic>"}). Searches the published realtimedata.ai '
        "copy. This is the ONLY source for claims about what the studio has built.",
    ),
    "draft_brief": (
        draft_brief,
        "draft_brief({}). Checks the model is ready to be written up and returns the "
        "open questions that must be shown as gaps.",
    ),
}


def tool_manual() -> str:
    return "\n".join(f"- {desc}" for _, desc in TOOLS.values())


def run_tool(state: SessionState, name: str, args: dict) -> ToolResult:
    fn = TOOLS.get(name, (None, ""))[0]
    if fn is None:
        raise ToolError(f"No tool named '{name}'. Available: {', '.join(TOOLS)}.")
    if not isinstance(args, dict):
        raise ToolError(f"Arguments for '{name}' must be an object.")
    out = fn(state, args)
    return out if isinstance(out, ToolResult) else ToolResult(out)
