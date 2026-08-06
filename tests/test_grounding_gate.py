"""The grounding gate is what stops the assistant writing the visitor's spec for
them out of industry knowledge. These cases are taken from real failures seen
while driving the live model, not invented."""

import json

import pytest

from app import capture
from app.capture import _grounding, _is_grounded, extract
from app.state import SessionState

VAGUE = ("We run a specialty pharmacy. I want a platform that tells us which prior "
         "authorizations are going to get denied before we submit them.")

CONCRETE = ("About 8,000 PAs a month across 40 payers. The data is a mess of faxes, "
            "portal screenshots and our EHR export.")

QUALITY = ("Honestly nobody owns data quality. The pharmacists find errors when a "
           "denial comes back three days later.")


# ------------------------------------------------------------------ ratios
def test_an_invented_data_estate_is_not_grounded():
    value = ("past prior authorization records, patient medical history, drug "
             "formulary data")
    assert not _is_grounded(value, "inferred", VAGUE)


def test_invented_document_variety_is_not_grounded():
    value = "various types of prior authorization forms and drug-specific requirements"
    assert not _is_grounded(value, "inferred", VAGUE)


def test_a_real_inference_from_their_words_is_grounded():
    value = "errors are only found after denial, suggesting incomplete data"
    assert _is_grounded(value, "inferred", QUALITY)


def test_a_stated_value_that_expands_their_abbreviation_survives():
    # "PAs" becomes "prior authorization requests"; a strict ratio would kill this,
    # which is why stated values only need to anchor rather than match.
    assert _is_grounded("8,000 prior authorization requests per month", "stated",
                        VAGUE + " " + CONCRETE)


def test_a_stated_value_with_no_anchor_at_all_is_rejected():
    assert not _is_grounded("nightly Kafka ingestion from Salesforce", "stated", VAGUE)


def test_quoting_them_directly_is_always_grounded():
    assert _is_grounded("faxes, portal screenshots and our EHR export", "stated",
                        CONCRETE)
    assert _is_grounded("faxes, portal screenshots and our EHR export", "inferred",
                        CONCRETE)


def test_grounding_ratio_is_zero_for_empty_content():
    assert _grounding("the and for", VAGUE) == (0, 0.0)


# ------------------------------------------------------------------ wiring
async def test_extract_drops_the_ungrounded_and_keeps_the_grounded(monkeypatch):
    session = SessionState(session_id="ground-test")
    session.add_turn("visitor", VAGUE)

    payload = {
        "thought": "They want denial prediction.",
        "requirements": [
            {"slot": "telos", "value": "know which prior authorizations get denied "
                                       "before we submit them", "confidence": "stated"},
            {"slot": "data_sources", "value": "past prior authorization records, "
                                              "patient medical history, drug formulary "
                                              "data", "confidence": "inferred"},
        ],
    }

    async def fake_chat(msgs, **kw):
        return json.dumps(payload)
    monkeypatch.setattr(capture, "chat", fake_chat)

    got = await extract(session, VAGUE)
    assert [r["slot"] for r in got["requirements"]] == ["telos"]


async def test_grounding_is_measured_against_the_whole_conversation(monkeypatch):
    session = SessionState(session_id="ground-test-2")
    session.add_turn("visitor", VAGUE)
    session.add_turn("assistant", "How many do you process?")
    session.add_turn("visitor", CONCRETE)

    payload = {"thought": "t", "requirements": [
        {"slot": "variety", "value": "faxes, portal screenshots and EHR export",
         "confidence": "stated"}]}

    async def fake_chat(msgs, **kw):
        return json.dumps(payload)
    monkeypatch.setattr(capture, "chat", fake_chat)

    got = await extract(session, CONCRETE)
    assert [r["slot"] for r in got["requirements"]] == ["variety"]
