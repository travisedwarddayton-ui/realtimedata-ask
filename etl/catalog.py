"""Build the queryable catalog for the RealtimeData tenant.

The canonical model is stored AS DATA so it can be filtered mid-task and cannot
drift from the tables it describes: structure is introspected live from Lance,
semantics are curated in MODEL below. Run after any schema change; it is an
idempotent merge_insert, so re-running is a no op.

    .venv/bin/python etl/catalog.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lancedb
import pyarrow as pa

from app.config import settings
from app.store import KEYS, SCHEMAS, ensure_tables

CATALOG = "re_catalog"
CATALOG_COLUMNS = "re_catalog_columns"

MODEL = {
    "ask_sessions": {
        "layer": "1-fact",
        "grain": "one row per visitor session on realtimedata.ai",
        "role": "The spine. Every other ask_ table hangs off session_id.",
        "answers": "How many people started a spec, how far they got, where they stopped.",
        "status": "built",
        "gotchas": ("ip_hash is a salted SHA256 truncated to 32 chars, never a raw "
                    "address, so it cannot be joined back to a person. "
                    "coverage_pct counts CONFIRMED core slots only, not inferred ones and not "
                    "the deep slots."),
    },
    "ask_turns": {
        "layer": "1-fact",
        "grain": "one row per message, key = session_id:seq",
        "role": "The conversation, including the ReAct trace behind each assistant turn.",
        "answers": "What was actually asked and answered; what the agent was reasoning about.",
        "status": "built",
        "gotchas": ("react_trace is a JSON array of {kind,text,tool,args,ts}; kind is "
                    "thought, action or observation. Visitor turns have an empty trace."),
    },
    "ask_requirements": {
        "layer": "2-dimension",
        "grain": "one row per session per taxonomy slot, key = session_id:dimension:slot",
        "role": "The requirements model itself, in the framework-graph taxonomy.",
        "answers": ("Which requirements a prospect could state, and which they could not. "
                    "The gaps are the more interesting half."),
        "status": "built",
        "gotchas": ("status is confirmed, proposed or gap. CONFIRMED means the visitor "
                    "stated it; PROPOSED means the assistant inferred it and the visitor "
                    "has not agreed; GAP ROWS ARE WRITTEN DELIBERATELY for core slots that "
                    "were never reached. A count of rows is not a count of answers, filter "
                    "status='confirmed'. ask_sessions.coverage_pct counts confirmed only, "
                    "which is why it can look low next to a long conversation."),
    },
    "ask_leads": {
        "layer": "1-fact",
        "grain": "one row per session that requested the brief by email",
        "role": "The commercial output: who wants the brief, and did it reach them.",
        "answers": "Which conversations turned into a contactable lead.",
        "status": "built",
        "gotchas": ("send_status is pending, sent, disabled, invalid_address or "
                    "failed:<ExceptionName>. sent_at is 0.0 when the send did not happen. "
                    "consent must be true for a row to exist."),
    },
    "ask_contacts": {
        "layer": "1-fact",
        "grain": "one row per enquiry written into the contact form, key = the enquiry itself",
        "role": "Inbound demand. Someone who wrote to the studio without ever running the interview.",
        "answers": "Who asked for work, from which page, in their own words, and whether the studio was told.",
        "status": "built",
        "gotchas": ("The key is sha256(email|organisation|message) truncated to 32, so a "
                    "double click converges on one row rather than writing the person twice, "
                    "and the first 8 chars are the reference the visitor was shown. "
                    "send_status is sent, disabled, invalid_address or failed:<ExceptionName>: "
                    "disabled means the row is the only record, so read this table rather than "
                    "an inbox. status is new until someone marks it answered. "
                    "session_id is empty unless the enquiry came out of an interview."),
    },
}

DIMENSION_NOTE = (
    "dimension is one of data, information, business, mission. "
    "Slot keys are defined in app/taxonomy.py, which is the single source of truth: "
    "data carries the 5 V's plus types/sources/processing/consumers, information "
    "carries the 15 COBIT 5 information quality criteria, business carries "
    "actors/outcomes/constraints, mission carries telos/refusals."
)

COLUMN_NOTES = {
    ("ask_requirements", "dimension"): DIMENSION_NOTE,
    ("ask_requirements", "slot"): "Join to app/taxonomy.py SLOTS_BY_KEY for label and why.",
    ("ask_requirements", "priority"): "1 = core, counted in coverage. 2 = deep, not counted.",
    ("ask_requirements", "evidence_turn"): "ask_turns.seq the value came from. -1 on gap rows.",
    ("ask_sessions", "coverage_detail"): ("JSON per dimension: confirmed, proposed, "
                                          "missing, open, deep, core_total, pct."),
    ("ask_turns", "seq"): "0 based within the session. Visitor and assistant share the sequence.",
    ("ask_contacts", "key"): ("sha256(email|organisation|message) truncated to 32. The first "
                              "8 chars are the reference the visitor was shown."),
    ("ask_contacts", "status"): "new until someone marks it answered.",
}

FKS = {
    ("ask_turns", "session_id"): "ask_sessions.session_id",
    ("ask_contacts", "session_id"): "ask_sessions.session_id, empty when the enquiry came straight off the page",
    ("ask_requirements", "session_id"): "ask_sessions.session_id",
    ("ask_leads", "session_id"): "ask_sessions.session_id",
}

CATALOG_SCHEMA = pa.schema([
    ("entity", pa.string()),
    ("layer", pa.string()),
    ("status", pa.string()),
    ("implemented_by", pa.string()),
    ("grain", pa.string()),
    ("role", pa.string()),
    ("answers", pa.string()),
    ("gotchas", pa.string()),
    ("row_count", pa.int64()),
])

CATALOG_COLUMNS_SCHEMA = pa.schema([
    ("key", pa.string()),
    ("entity", pa.string()),
    ("column_name", pa.string()),
    ("data_type", pa.string()),
    ("is_key", pa.bool_()),
    ("fk_to", pa.string()),
    ("note", pa.string()),
])


def main() -> None:
    ensure_tables()
    db = lancedb.connect(settings.lakehouse_uri)
    names = db.list_tables()
    have = set(getattr(names, "tables", names))

    for name, schema in ((CATALOG, CATALOG_SCHEMA),
                         (CATALOG_COLUMNS, CATALOG_COLUMNS_SCHEMA)):
        if name not in have:
            db.create_table(name, schema=schema)

    entity_rows, column_rows = [], []
    for entity, meta in MODEL.items():
        tbl = db.open_table(entity)
        entity_rows.append({
            "entity": entity,
            "layer": meta["layer"],
            "status": meta["status"],
            "implemented_by": f"{settings.lakehouse_uri}/{entity}.lance",
            "grain": meta["grain"],
            "role": meta["role"],
            "answers": meta["answers"],
            "gotchas": meta["gotchas"],
            "row_count": tbl.count_rows(),
        })
        for field in SCHEMAS[entity]:                      # introspected, cannot drift
            column_rows.append({
                "key": f"{entity}.{field.name}",
                "entity": entity,
                "column_name": field.name,
                "data_type": str(field.type),
                "is_key": KEYS[entity] == field.name,
                "fk_to": FKS.get((entity, field.name), ""),
                "note": COLUMN_NOTES.get((entity, field.name), ""),
            })

    (db.open_table(CATALOG).merge_insert("entity")
       .when_matched_update_all().when_not_matched_insert_all()
       .execute(pa.Table.from_pylist(entity_rows, schema=CATALOG_SCHEMA)))
    (db.open_table(CATALOG_COLUMNS).merge_insert("key")
       .when_matched_update_all().when_not_matched_insert_all()
       .execute(pa.Table.from_pylist(column_rows, schema=CATALOG_COLUMNS_SCHEMA)))

    print(f"catalog: {len(entity_rows)} entities, {len(column_rows)} columns "
          f"-> {settings.lakehouse_uri}")


if __name__ == "__main__":
    main()
