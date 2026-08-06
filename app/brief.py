"""Deterministic assembly of the requirements brief.

The brief is built from recorded slot values only. No model call writes it,
because a generated brief would be a place for an unrecorded assumption to enter
the document and then be read back later as if the visitor had said it. What was
not captured appears as an open question, in the taxonomy's own words about why
it matters.
"""

from __future__ import annotations

import time
from typing import List

from .state import SessionState
from .taxonomy import DIMENSIONS, SLOTS_BY_KEY, SLOT_KEYS_BY_DIMENSION
from .voice import clean, EMAIL, PAGE


def build_brief(session: SessionState, level: str = PAGE) -> str:
    cov = session.coverage()
    out: List[str] = []
    stamp = time.strftime("%d %B %Y", time.gmtime())

    out.append("# Requirements brief")
    out.append("")
    proposed = cov["proposed"]
    also = ""
    if proposed == 1:
        also = (" One more was inferred from what you said and still needs a yes or a "
                "no from you.")
    elif proposed > 1:
        also = (f" A further {proposed} were inferred from what you said and still "
                f"need a yes or a no from you.")
    out.append(f"Assembled {stamp} from your conversation on realtimedata.ai. "
               f"You confirmed {cov['confirmed']} of {cov['total']} core requirements, "
               f"which is {cov['pct']} percent.{also}")
    out.append("")
    out.append("Confirmed items are your words. Items marked to confirm are the "
               "assistant's reading of your words and may be wrong. Open questions were "
               "never reached, and nothing has been filled in on your behalf. Those "
               "questions are the ones that cost the most to answer late.")
    out.append("")

    for dkey, dim in DIMENSIONS.items():
        d = cov["dimensions"][dkey]
        out.append(f"## {dim.label}")
        out.append("")
        out.append(f"*{dim.intent}*")
        out.append("")

        stated = [k for k in SLOT_KEYS_BY_DIMENSION[dkey]
                  if k in session.requirements
                  and session.requirements[k].confidence == "stated"]
        inferred = [k for k in SLOT_KEYS_BY_DIMENSION[dkey]
                    if k in session.requirements
                    and session.requirements[k].confidence != "stated"]

        if stated:
            for k in stated:
                out.append(f"**{SLOTS_BY_KEY[k].label}**: {session.requirements[k].value}")
                out.append("")
        else:
            out.append("You did not confirm anything in this dimension yet.")
            out.append("")

        if inferred:
            out.append("To confirm, this was inferred and not stated:")
            out.append("")
            for k in inferred:
                out.append(f"{SLOTS_BY_KEY[k].label}. Read as: "
                           f"{session.requirements[k].value}. Correct?")
                out.append("")

        if d["missing"]:
            out.append("Open questions:")
            out.append("")
            for k in d["missing"]:
                s = SLOTS_BY_KEY[k]
                out.append(f"{s.label}. {s.probe} Why it matters: {s.why}")
                out.append("")

    out.append("## What happens next")
    out.append("")
    out.append("The open questions above are the agenda for a real conversation. "
               "Bring this brief to it. If the answers change the shape of the platform, "
               "that is the brief doing its job before anything gets built.")
    out.append("")

    text = "\n".join(out)
    return clean(text, EMAIL if level == EMAIL else PAGE)
