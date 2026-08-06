"""Canonical requirements taxonomy for the realtimedata.ai discovery assistant.

SINGLE SOURCE OF TRUTH. Nothing else in this service may define, rename or
subset these dimensions/slots -- import from here. This mirrors the taxonomy the
framework-graph pipeline already uses so a web interview and a discovery-call
teardown produce the same shape of model:

  data          framework-graph phase "data requirements"
                5 V's + types / sources / processing / consumers
  information   framework-graph phase "information requirements"
                COBIT 5 Information Quality, 15 criteria in 3 groups
  business      actors / outcomes / constraints
  mission       telos: what the platform is FOR, and what it refuses to do

`priority` 1 = core, asked in every session. `priority` 2 = deep, asked only
when the visitor is engaged and the core of that dimension is already covered.
Coverage is always reported against priority-1 slots so a session can honestly
reach "complete" without interrogating a stranger for forty turns.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass(frozen=True)
class Slot:
    key: str
    dimension: str
    label: str
    probe: str          # seed probe; the model rewrites it in context, never reads it aloud verbatim
    why: str            # why a spec is wrong without it -- used in the brief's gap notes
    priority: int       # 1 = core, 2 = deep
    group: str = ""     # sub-grouping (COBIT category, etc.)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Dimension:
    key: str
    label: str
    intent: str


DIMENSIONS: Dict[str, Dimension] = {
    "data": Dimension(
        key="data",
        label="Data requirements",
        intent="What the platform must physically hold and move, and what shape it arrives in.",
    ),
    "information": Dimension(
        key="information",
        label="Information requirements",
        intent="What has to be TRUE of the information once it exists, before anyone can act on it.",
    ),
    "business": Dimension(
        key="business",
        label="Business requirements",
        intent="Who acts, what outcome they are accountable for, and what bounds the solution.",
    ),
    "mission": Dimension(
        key="mission",
        label="Mission requirements",
        intent="What the platform is for, and what it must refuse to do even when asked.",
    ),
}


SLOTS: List[Slot] = [
    # ---------------- data: the 5 V's ----------------
    Slot("volume", "data", "Volume",
         "How much data is in play, today and in two years: rows, files, gigabytes, whichever they think in.",
         "Volume sets the storage and compute tier. Guessing it is how a design gets rebuilt at month six.",
         1, "5 V's"),
    Slot("velocity", "data", "Velocity",
         "How fast it arrives and how fresh an answer has to be: real time, hourly, nightly batch.",
         "Velocity decides streaming versus batch. It is the single most expensive requirement to discover late.",
         1, "5 V's"),
    Slot("variety", "data", "Variety",
         "How many distinct shapes and sources: tables, documents, images, audio, third party feeds.",
         "Variety drives the integration surface, which is usually where the real cost sits.",
         1, "5 V's"),
    Slot("veracity", "data", "Veracity",
         "How trustworthy the data is today: who decides a record is wrong, and how they find out.",
         "Veracity is the requirement people skip and then spend a year on. A platform on untrusted data is a rumour engine.",
         1, "5 V's"),
    Slot("value", "data", "Value",
         "Which part of this data actually changes a decision, and what that decision is worth.",
         "Without value the project cannot be sized or defended to a finance owner.",
         1, "5 V's"),

    # ---------------- data: shape ----------------
    Slot("data_types", "data", "Data types",
         "The concrete types involved: structured records, free text, images, telemetry, geospatial.",
         "Types determine the storage engine and whether any modelling is even applicable.",
         2, "Shape"),
    Slot("data_sources", "data", "Data sources",
         "Where each feed originates: named systems, vendors, APIs, spreadsheets, people typing.",
         "Named sources are what make an integration plan real rather than aspirational.",
         1, "Shape"),
    Slot("data_processing", "data", "Processing",
         "What has to happen between arrival and use: cleaning, joining, enrichment, modelling.",
         "Processing is the work. Leaving it implicit is how estimates come in wrong by a factor.",
         2, "Shape"),
    Slot("data_consumers", "data", "Consumers",
         "Who or what reads the output: named roles, downstream systems, customers, regulators.",
         "Consumers set the interface and the service level. A platform with no named consumer has no requirement.",
         1, "Shape"),

    # ---------------- information: COBIT 5 intrinsic ----------------
    Slot("accuracy", "information", "Accuracy",
         "How close to correct an answer has to be before it is usable, and who calls that.",
         "An accuracy bar is what turns a demo into an acceptance criterion.",
         1, "Intrinsic"),
    Slot("objectivity", "information", "Objectivity",
         "Whether the information must be free of a party's spin, and who would be tempted to apply it.",
         "Objectivity is what stops a reporting layer becoming an internal negotiation.",
         2, "Intrinsic"),
    Slot("believability", "information", "Believability",
         "What it would take for the sceptic in the room to believe an answer: citation, lineage, a second source.",
         "A correct answer nobody believes changes no decisions. This is usually the real adoption requirement.",
         1, "Intrinsic"),
    Slot("reputation", "information", "Reputation",
         "Which sources carry authority here, and which ones are quietly distrusted.",
         "Source reputation decides precedence when two systems disagree, which they will.",
         2, "Intrinsic"),

    # ---------------- information: COBIT 5 contextual and representational ----------------
    Slot("relevancy", "information", "Relevancy",
         "Which questions the platform must answer, in the asker's own words.",
         "Relevancy is scope. Without it, everything is in scope.",
         1, "Contextual"),
    Slot("completeness", "information", "Completeness",
         "What counts as a complete answer, and what may be legitimately missing.",
         "Completeness defines when the system is allowed to say it does not know instead of guessing.",
         1, "Contextual"),
    Slot("currency", "information", "Currency",
         "How stale an answer may be before it is wrong rather than merely old.",
         "Currency is the requirement that sets the refresh budget and the caching rules.",
         1, "Contextual"),
    Slot("appropriate_amount", "information", "Appropriate amount",
         "How much detail the reader wants: one number, a short brief, or the full working.",
         "Wrong volume of information gets a good system ignored.",
         2, "Contextual"),
    Slot("concise_representation", "information", "Concise representation",
         "The form the answer should take: a figure, a sentence, a table, an alert.",
         "Form is a requirement, not a styling choice, once a decision hangs on it.",
         2, "Contextual"),
    Slot("consistent_representation", "information", "Consistent representation",
         "Whether the same metric must read identically across teams, reports and systems.",
         "Inconsistent representation is how two departments end up with two truths.",
         2, "Contextual"),
    Slot("interpretability", "information", "Interpretability",
         "Whether the reader needs to see how a number was derived, not only the number.",
         "Interpretability is what makes an answer auditable rather than merely displayed.",
         2, "Contextual"),
    Slot("understandability", "information", "Understandability",
         "The vocabulary and expertise of the reader, in their terms not the builder's.",
         "A platform that speaks the wrong dialect gets routed around.",
         2, "Contextual"),
    Slot("ease_of_manipulation", "information", "Ease of manipulation",
         "Whether users need to slice, export, and recombine, or only read.",
         "This is the difference between a report and a tool, and it changes the build.",
         2, "Contextual"),

    # ---------------- information: COBIT 5 security and accessibility ----------------
    Slot("availability", "information", "Availability",
         "When the information must be reachable, and what breaks during an outage.",
         "Availability is the operational bar. It sets cost more than almost anything else.",
         1, "Security"),
    Slot("restricted_access", "information", "Restricted access",
         "Who must never see what: regulated data, personal data, commercial boundaries.",
         "Restricted access is the requirement that is unrecoverable if discovered after launch.",
         1, "Security"),

    # ---------------- business ----------------
    Slot("actors", "business", "Actors",
         "The named roles who touch this: who requests, who approves, who is accountable when it is wrong.",
         "Actors turn a wish into an owned process. No actor, no adoption.",
         1),
    Slot("outcomes", "business", "Outcomes",
         "The business result that would count as success, stated as something measurable.",
         "The outcome is what the whole spec is traced back to. Everything else is a means.",
         1),
    Slot("constraints", "business", "Constraints",
         "Budget, deadline, regulation, existing systems that cannot be replaced, team capacity.",
         "Constraints are what make a design real. A design that ignores them is a wish list.",
         1),

    # ---------------- mission ----------------
    Slot("telos", "mission", "Telos",
         "What this platform is ultimately for, beyond the immediate feature.",
         "Telos is what settles every later trade off. Without it, arguments have no referee.",
         1),
    Slot("refusals", "mission", "Refusals",
         "What the platform must refuse to do even when a user asks: guess, act unsupervised, expose a person.",
         "Stated refusals are what make a system trustworthy. They are requirements, not disclaimers.",
         1),
]

SLOTS_BY_KEY: Dict[str, Slot] = {s.key: s for s in SLOTS}

SLOT_KEYS_BY_DIMENSION: Dict[str, List[str]] = {
    d: [s.key for s in SLOTS if s.dimension == d] for d in DIMENSIONS
}

CORE_KEYS_BY_DIMENSION: Dict[str, List[str]] = {
    d: [s.key for s in SLOTS if s.dimension == d and s.priority == 1] for d in DIMENSIONS
}

CORE_KEYS: List[str] = [s.key for s in SLOTS if s.priority == 1]


def slot(key: str) -> Slot | None:
    return SLOTS_BY_KEY.get(key)


def is_valid_slot(key: str) -> bool:
    return key in SLOTS_BY_KEY


def is_valid_dimension(key: str) -> bool:
    return key in DIMENSIONS


def taxonomy_digest() -> str:
    """Compact rendering of the map for the system prompt. Deterministic."""
    lines = []
    for dkey, dim in DIMENSIONS.items():
        lines.append(f"{dim.label.upper()} ({dkey}) -- {dim.intent}")
        for s in SLOTS:
            if s.dimension != dkey:
                continue
            tag = "core" if s.priority == 1 else "deep"
            grp = f"[{s.group}] " if s.group else ""
            lines.append(f"  - {s.key} ({tag}) {grp}{s.label}: {s.probe}")
        lines.append("")
    return "\n".join(lines).strip()
