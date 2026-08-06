"""Capture is the node that must not lose or invent a requirement."""

import json

import pytest

from app import capture
from app.capture import _is_echo, _salvage, capture_schema, extract, slot_menu
from app.state import SessionState
from app.taxonomy import SLOTS_BY_KEY


@pytest.fixture
def session():
    s = SessionState(session_id="cap-test")
    s.add_turn("visitor", "8,000 prior authorizations a month across 40 payers.")
    return s


# ------------------------------------------------------------------ schema
def test_schema_pins_slots_to_the_taxonomy():
    enum = capture_schema()["properties"]["requirements"]["items"]["properties"]["slot"]["enum"]
    assert set(enum) == set(SLOTS_BY_KEY)


def test_schema_bounds_output_so_it_cannot_be_truncated_away():
    reqs = capture_schema()["properties"]["requirements"]
    assert reqs["maxItems"] == capture.MAX_ITEMS
    assert reqs["items"]["properties"]["value"]["maxLength"] == capture.MAX_VALUE_CHARS


def test_slot_menu_excludes_probe_text_that_the_model_would_echo():
    menu = slot_menu()
    for s in SLOTS_BY_KEY.values():
        assert s.key in menu
        assert s.probe not in menu
        assert s.why not in menu


# ------------------------------------------------------------------ echo guard
def test_echo_guard_rejects_the_taxonomy_probe_verbatim():
    probe = SLOTS_BY_KEY["veracity"].probe
    assert _is_echo("veracity", probe)


def test_echo_guard_rejects_a_probe_fragment():
    assert _is_echo("veracity", "who decides a record is wrong, and how they find out")


def test_echo_guard_rejects_the_why_text():
    assert _is_echo("accuracy", SLOTS_BY_KEY["accuracy"].why)


def test_echo_guard_allows_a_real_answer():
    assert not _is_echo("veracity",
                        "nobody owns it, pharmacists find errors three days later")


def test_echo_guard_allows_a_short_concrete_answer():
    assert not _is_echo("volume", "8,000 PAs a month")


# ------------------------------------------------------------------ salvage
def test_salvage_recovers_items_from_truncated_json():
    truncated = ('{"thought": "They gave volume and variety.", "requirements": ['
                 '{"slot": "volume", "value": "8,000 a month", "confidence": "stated"},'
                 '{"slot": "variety", "value": "faxes and screenshots", '
                 '"confidence": "stated"},{"slot": "veracity", "val')
    got = _salvage(truncated)
    assert got["thought"].startswith("They gave volume")
    assert [i["slot"] for i in got["requirements"]] == ["volume", "variety"]


def test_salvage_of_unusable_text_is_empty_not_an_exception():
    got = _salvage("total garbage, no json here")
    assert got["requirements"] == []


# ------------------------------------------------------------------ extract
async def _run_extract(monkeypatch, session, payload):
    async def fake_chat(msgs, **kw):
        return json.dumps(payload)
    monkeypatch.setattr(capture, "chat", fake_chat)
    return await extract(session, session.turns[-1].text)


async def test_extract_keeps_a_grounded_value(monkeypatch, session):
    got = await _run_extract(monkeypatch, session, {
        "thought": "Volume and payer count are now concrete.",
        "requirements": [{"slot": "volume", "value": "8,000 PAs a month",
                          "confidence": "stated"}]})
    assert got["requirements"] == [
        {"slot": "volume", "value": "8,000 PAs a month", "confidence": "stated"}]


async def test_extract_drops_an_echoed_taxonomy_definition(monkeypatch, session):
    got = await _run_extract(monkeypatch, session, {
        "thought": "t",
        "requirements": [{"slot": "veracity", "value": SLOTS_BY_KEY["veracity"].probe,
                          "confidence": "inferred"}]})
    assert got["requirements"] == []


async def test_extract_drops_placeholder_values(monkeypatch, session):
    got = await _run_extract(monkeypatch, session, {
        "thought": "t",
        "requirements": [{"slot": "value", "value": "not specified",
                          "confidence": "inferred"},
                         {"slot": "velocity", "value": "N/A", "confidence": "stated"}]})
    assert got["requirements"] == []


async def test_extract_drops_an_unknown_slot(monkeypatch, session):
    got = await _run_extract(monkeypatch, session, {
        "thought": "t",
        "requirements": [{"slot": "budget", "value": "100k", "confidence": "stated"}]})
    assert got["requirements"] == []


async def test_extract_deduplicates_a_repeated_slot(monkeypatch, session):
    got = await _run_extract(monkeypatch, session, {
        "thought": "t",
        "requirements": [{"slot": "volume", "value": "8,000 a month", "confidence": "stated"},
                         {"slot": "volume", "value": "8000 monthly", "confidence": "stated"}]})
    assert len(got["requirements"]) == 1


async def test_extract_degrades_an_invalid_confidence_to_inferred(monkeypatch, session):
    got = await _run_extract(monkeypatch, session, {
        "thought": "t",
        "requirements": [{"slot": "volume", "value": "8,000 a month",
                          "confidence": "definitely"}]})
    assert got["requirements"][0]["confidence"] == "inferred"


async def test_extract_caps_the_number_of_items(monkeypatch, session):
    many = [{"slot": k, "value": f"real answer about {k}", "confidence": "stated"}
            for k in list(SLOTS_BY_KEY)[:20]]
    got = await _run_extract(monkeypatch, session, {"thought": "t", "requirements": many})
    assert len(got["requirements"]) <= capture.MAX_ITEMS
