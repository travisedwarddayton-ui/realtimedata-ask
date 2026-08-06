import pytest

from app.brief import build_brief
from app.corpus import Chunk, Retriever
from app.state import SessionState
from app.tools import ToolError, run_tool
from app import corpus, voice


@pytest.fixture
def session():
    s = SessionState(session_id="test-session")
    s.add_turn("visitor", "We want a claims quality platform.")
    return s


# ---------------------------------------------------------------- record
def test_record_requirement_captures_and_moves_coverage(session):
    before = session.coverage()["pct"]
    out = run_tool(session, "record_requirement",
                   {"slot": "volume", "value": "40 million claims a year"}).observation
    assert "Recorded" in out
    assert session.requirements["volume"].value == "40 million claims a year"
    assert session.coverage()["pct"] > before


def test_recording_the_same_slot_twice_updates_rather_than_duplicates(session):
    run_tool(session, "record_requirement", {"slot": "volume", "value": "40m"})
    run_tool(session, "record_requirement", {"slot": "volume", "value": "60m"})
    assert len(session.requirements) == 1
    assert session.requirements["volume"].value == "60m"


def test_a_hallucinated_slot_is_rejected(session):
    with pytest.raises(ToolError) as e:
        run_tool(session, "record_requirement", {"slot": "budget", "value": "100k"})
    assert "not a slot" in str(e.value)
    assert session.requirements == {}


def test_an_empty_value_is_rejected(session):
    with pytest.raises(ToolError):
        run_tool(session, "record_requirement", {"slot": "volume", "value": "  "})


def test_unknown_confidence_degrades_to_inferred(session):
    run_tool(session, "record_requirement",
             {"slot": "volume", "value": "40m", "confidence": "certain"})
    assert session.requirements["volume"].confidence == "inferred"


def test_unknown_tool_is_rejected(session):
    with pytest.raises(ToolError):
        run_tool(session, "delete_everything", {})


# ---------------------------------------------------------------- coverage
def test_coverage_check_reports_open_slots(session):
    out = run_tool(session, "coverage_check", {"dimension": "mission"}).observation
    assert "telos" in out and "refusals" in out


def test_coverage_check_rejects_a_bad_dimension(session):
    with pytest.raises(ToolError):
        run_tool(session, "coverage_check", {"dimension": "vibes"})


def test_pick_next_slot_prefers_mission_before_detail(session):
    out = run_tool(session, "pick_next_slot", {}).observation
    assert "mission.telos" in out


def test_pick_next_slot_reports_completion(session):
    for d in ("mission", "business", "data", "information"):
        from app.taxonomy import CORE_KEYS_BY_DIMENSION
        for k in CORE_KEYS_BY_DIMENSION[d]:
            session.record(d, k, "x", 0)
    assert "No core slots left open" in run_tool(session, "pick_next_slot", {}).observation


# ---------------------------------------------------------------- capability
def test_capability_lookup_is_grounded_in_the_site(session, monkeypatch):
    fake = Retriever([Chunk("index.html", "The library",
                            "611,789 indexed passages across 1,224 works.")])
    monkeypatch.setattr(corpus, "_retriever", fake)
    out = run_tool(session, "capability_lookup", {"query": "library passages"}).observation
    assert "611,789" in out
    assert "[/#The library]" in out          # answer carries where it came from


def test_capability_lookup_ignores_chunks_that_only_glance_off_the_query(monkeypatch):
    from app.state import SessionState
    s = SessionState(session_id="t2")
    fake = Retriever([
        Chunk("index.html", "Library", "611,789 indexed passages across 1,224 works."),
        Chunk("index.html", "Contact", "The studio answers email."),
    ])
    monkeypatch.setattr(corpus, "_retriever", fake)
    out = run_tool(s, "capability_lookup", {"query": "indexed passages library"}).observation
    assert "611,789" in out
    assert "The studio answers email" not in out


def test_capability_lookup_abstains_when_the_site_says_nothing(session, monkeypatch):
    monkeypatch.setattr(corpus, "_retriever", Retriever([]))
    out = run_tool(session, "capability_lookup", {"query": "quantum trading"}).observation
    assert "Nothing on the published site" in out


# ---------------------------------------------------------------- brief
def test_draft_brief_refuses_when_nothing_was_captured(session):
    with pytest.raises(ToolError):
        run_tool(session, "draft_brief", {})


def test_draft_brief_names_the_gaps(session):
    session.record("mission", "telos", "cut claim rework", 0)
    out = run_tool(session, "draft_brief", {})
    assert "refusals" in out.observation
    assert "never fill" in out.directive.lower()
    assert "never fill" not in out.observation.lower()   # coaching stays off the page


def test_brief_lists_captured_values_and_open_questions(session):
    session.record("data", "volume", "40 million claims a year", 0)
    session.record("mission", "telos", "cut claim rework", 0)
    md = build_brief(session)
    assert "40 million claims a year" in md
    assert "Open questions" in md
    assert "Veracity" in md          # an untouched core slot must appear as a gap


def test_brief_marks_inferred_values_for_confirmation(session):
    session.record("data", "velocity", "nightly batch", 0, confidence="inferred")
    md = build_brief(session)
    assert "To confirm, this was inferred and not stated" in md
    assert "Read as: nightly batch. Correct?" in md


def test_an_inferred_slot_does_not_count_as_coverage(session):
    session.record("data", "velocity", "nightly batch", 0, confidence="inferred")
    cov = session.coverage()
    assert cov["pct"] == 0
    assert cov["confirmed"] == 0 and cov["proposed"] == 1
    assert "velocity" in cov["dimensions"]["data"]["proposed"]
    assert "velocity" not in cov["dimensions"]["data"]["missing"]


def test_confirming_an_inferred_slot_moves_coverage(session):
    session.record("data", "velocity", "nightly batch", 0, confidence="inferred")
    before = session.coverage()["pct"]
    session.record("data", "velocity", "nightly batch, they confirmed", 1,
                   confidence="stated")
    assert session.coverage()["pct"] > before


def test_pick_next_slot_pushes_an_inference_back_for_confirmation(session):
    from app.taxonomy import CORE_KEYS_BY_DIMENSION
    for d in ("mission", "business", "data", "information"):
        for k in CORE_KEYS_BY_DIMENSION[d]:
            session.record(d, k, "x", 0, confidence="stated")
    session.record("data", "velocity", "nightly batch", 0, confidence="inferred")
    out = run_tool(session, "pick_next_slot", {})
    assert "data.velocity" in out.observation
    assert "have not confirmed" in out.observation
    assert "Do not call another tool" in out.directive
    assert "Do not call another tool" not in out.observation


def test_brief_never_invents_a_value_for_an_open_slot(session):
    session.record("mission", "telos", "cut claim rework", 0)
    md = build_brief(session)
    # the refusals slot was never answered, so its label must appear only under
    # open questions and never as a stated value line
    assert "**Refusals**" not in md


def test_brief_obeys_house_style_at_both_levels(session):
    session.record("data", "volume", "40m claims — annually", 0)
    assert voice.violations(build_brief(session), voice.PAGE) == []
    assert voice.violations(build_brief(session, voice.EMAIL), voice.EMAIL) == []
