"""Decide what the visitor's latest turn is FOR, before anything acts on it.

Interviewing someone and answering a question about the practice are different
jobs, and running the interview's extractor over a question loses data in both
directions at once: the question gets filed as though it were a requirement, and
the question itself never gets answered.

Observed on the live model, 2026-08-06. "How do you actually build agents? What
is your approach to requirements and LangGraph specifications?" was captured into
six slots as inferred requirements (processing, sources, consumers, types,
outcomes, constraints) and never reached `capability_lookup`. The visitor asked
how the studio thinks and was quietly enrolled in an interview instead.

This is the same failure shape ARCHITECTURE.md already records for capture: one
prompt asked to do two things does the more salient one. The fix there was to
give extraction its own node with a decoder constrained to the taxonomy enum.
The fix here is the same shape, because prompt emphasis is not a control for it.

Fails closed to "requirements": anything unclassifiable behaves exactly as it did
before this node existed, so the interview can never be lost to a bad call here.
"""

from __future__ import annotations

import json
import logging
from typing import List

from .llm import chat
from .state import SessionState

log = logging.getLogger("ask.intent")

REQUIREMENTS = "requirements"
PRACTICE = "practice"

SYSTEM = """You classify one message. You do not answer it.

The test is simple: does the message describe the VISITOR'S own system, or does
it ask about OURS?

Return "practice" when it asks about Realtime Data: how it works, how it builds,
its method, its architecture, its rules, what it has already built, or who is
behind it. This includes every question about the way work is done, however it is
phrased. "How do you ...", "What is your approach to ...", "Why do you ...",
"Why must ...", "What happens if ...", "What is a ...", "Have you built ...",
"Can you show me ..." are all practice when the subject is our method or our
work rather than their project. A question that names one of our own terms, such
as a specification, a gate, a graph, a requirement, coherence or grounding, and
does not describe the visitor's own system, is practice.

Asking what we can do for them is still asking about us. "What can an agent
actually do for us", "could this work for our team", "can you help with X" are
practice: they name no system of their own, they ask about our capability. It
becomes requirements only once they describe what they have or what they want
built.

Return "requirements" when the message describes something the visitor wants
built, or answers a question they were asked about their own system. Their data,
their users, their constraints, their outcomes are all requirements.

When a message does both, prefer "requirements": the interview is the default job
and a practice question can be answered on the next turn. When it is a question
with no description of the visitor's own system in it at all, that is "practice".
When you still cannot tell, return "requirements".
"""


def intent_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": [REQUIREMENTS, PRACTICE]},
        },
        "required": ["intent"],
        "additionalProperties": False,
    }


async def classify(session: SessionState, message: str) -> str:
    """Return REQUIREMENTS or PRACTICE. Never raises."""
    if not (message or "").strip():
        return REQUIREMENTS

    context: List[str] = [
        f"{'Visitor' if t.role == 'visitor' else 'Assistant'}: {t.text}"
        for t in session.turns[-4:-1]
    ]
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (
            ("Conversation so far:\n" + "\n".join(context) + "\n\n" if context
             else "(this is their first message)\n\n")
            + f"Their latest message:\n{message}"
        )},
    ]

    try:
        raw = await chat(msgs, temperature=0.0, max_tokens=64,
                         json_schema=intent_schema(), schema_name="intent")
        value = (json.loads(raw).get("intent") or "").strip().lower()
    except Exception:
        # Classification is an optimisation on top of the interview, never a
        # gate in front of it. A failure here must not cost the visitor a turn.
        log.exception("intent classify failed for session %s", session.session_id)
        return REQUIREMENTS

    return PRACTICE if value == PRACTICE else REQUIREMENTS
