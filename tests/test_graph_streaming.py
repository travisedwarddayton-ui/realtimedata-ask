"""Graph level behaviour, with the model stubbed so the assertions are about the
loop and not about what a language model felt like saying."""

import pytest

from app import react_graph, capture as capture_mod
from app.react_graph import Emitter, run_turn
from app.state import SessionState
from app import voice


async def drain(emitter):
    out = []
    while not emitter.queue.empty():
        item = await emitter.queue.get()
        if item is None:
            break
        out.append(item)
    return out


def text_of(events, kind):
    return "".join(e.get("text", "") for e in events if e["type"] == kind)


@pytest.fixture(autouse=True)
def no_persist(monkeypatch):
    async def noop(state):
        return {}
    monkeypatch.setattr(react_graph, "persist", noop)
    react_graph.GRAPH = react_graph.build_graph()
    yield
    react_graph.GRAPH = react_graph.build_graph()


@pytest.fixture(autouse=True)
def no_capture(monkeypatch):
    async def empty(session, message):
        return {"thought": "", "requirements": []}
    monkeypatch.setattr(react_graph, "extract", empty)


def scripted(*responses):
    """Feed the reason node canned completions, one per call, char by char."""
    calls = {"n": 0}

    async def fake_stream(messages, **kw):
        i = min(calls["n"], len(responses) - 1)
        calls["n"] += 1
        for ch in responses[i]:
            yield ch
    return fake_stream, calls


@pytest.fixture
def session():
    s = SessionState(session_id="graph-test")
    s.add_turn("visitor", "We want to predict claim denials.")
    return s


# ------------------------------------------------------------------ streaming
async def test_reply_streams_and_words_are_not_glued_together(monkeypatch, session):
    fake, _ = scripted("THOUGHT: They named a prediction problem.\n"
                       "FINAL: Who acts on a flagged claim before it goes out?\n")
    monkeypatch.setattr(react_graph, "llm_stream", fake)
    em = Emitter()
    await run_turn(session, em)
    events = await drain(em)
    assert text_of(events, "reply_delta").strip() == \
        "Who acts on a flagged claim before it goes out?"
    assert text_of(events, "thought_delta").strip() == \
        "They named a prediction problem."


async def test_a_tool_call_produces_a_visible_action_and_observation(monkeypatch, session):
    fake, _ = scripted(
        'THOUGHT: I should ask the costly one.\nACTION: pick_next_slot\nACTION_INPUT: {}\n',
        "THOUGHT: Telos is open.\nFINAL: What is this platform ultimately for?\n")
    monkeypatch.setattr(react_graph, "llm_stream", fake)
    em = Emitter()
    await run_turn(session, em)
    events = await drain(em)
    kinds = [e["type"] for e in events]
    assert "action" in kinds and "observation" in kinds
    action = next(e for e in events if e["type"] == "action")
    assert action["tool"] == "pick_next_slot"


# ------------------------------------------------------------------ resilience
async def test_prose_reply_is_repaired_rather_than_dropped(monkeypatch, session):
    fake, calls = scripted(
        "Sure, tell me more about your data.",                       # no markers
        "THOUGHT: Recovered.\nFINAL: What data do you hold today?\n")
    monkeypatch.setattr(react_graph, "llm_stream", fake)
    em = Emitter()
    await run_turn(session, em)
    events = await drain(em)
    assert calls["n"] == 2                                            # one repair call
    assert "What data do you hold today?" in text_of(events, "reply_delta")


async def test_unrepairable_prose_still_reaches_the_visitor(monkeypatch, session):
    fake, _ = scripted("Sure, tell me more.", "Still no markers here.")
    monkeypatch.setattr(react_graph, "llm_stream", fake)
    em = Emitter()
    reply = await run_turn(session, em)
    events = await drain(em)
    assert reply
    assert text_of(events, "reply_delta").strip() == reply
    assert "THOUGHT" not in reply


async def test_repeated_identical_tool_call_is_stopped(monkeypatch, session):
    fake, calls = scripted(
        'THOUGHT: a.\nACTION: pick_next_slot\nACTION_INPUT: {}\n',
        'THOUGHT: b.\nACTION: pick_next_slot\nACTION_INPUT: {}\n',
        "THOUGHT: Fine.\nFINAL: What is this platform for?\n")
    monkeypatch.setattr(react_graph, "llm_stream", fake)
    em = Emitter()
    await run_turn(session, em)
    events = await drain(em)
    obs = [e["text"] for e in events if e["type"] == "observation"]
    assert any("Same call as before" in o for o in obs)
    # the coaching that follows it must not reach the page
    assert not any("Stop calling tools" in o for o in obs)


async def test_model_outage_hands_off_instead_of_guessing(monkeypatch, session):
    from app.llm import LLMUnavailable

    async def dead(messages, **kw):
        raise LLMUnavailable("down")
        yield  # pragma: no cover
    monkeypatch.setattr(react_graph, "llm_stream", dead)
    em = Emitter()
    reply = await run_turn(session, em)
    events = await drain(em)
    assert any(e["type"] == "error" and e["message"] == "model_unavailable"
               for e in events)
    assert "realtimedata.ai" in reply or "@" in reply
    assert session.requirements == {}


# ------------------------------------------------------------------ house style
async def test_streamed_reply_carries_no_banned_punctuation(monkeypatch, session):
    fake, _ = scripted("THOUGHT: t — and more.\n"
                       "FINAL: Data — information — business | mission.\n")
    monkeypatch.setattr(react_graph, "llm_stream", fake)
    em = Emitter()
    await run_turn(session, em)
    events = await drain(em)
    assert voice.violations(text_of(events, "reply_delta")) == []
    assert voice.violations(text_of(events, "thought_delta")) == []


# ------------------------------------------------------------------ capture wiring
async def test_capture_records_before_the_loop_reasons(monkeypatch, session):
    async def found(sess, message):
        return {"thought": "They gave volume.",
                "requirements": [{"slot": "volume", "value": "8,000 a month",
                                  "confidence": "stated"}]}
    monkeypatch.setattr(react_graph, "extract", found)
    fake, _ = scripted("THOUGHT: Got it.\nFINAL: And how fast does it arrive?\n")
    monkeypatch.setattr(react_graph, "llm_stream", fake)
    em = Emitter()
    await run_turn(session, em)
    assert session.requirements["volume"].value == "8,000 a month"


async def test_capture_outage_does_not_kill_the_turn(monkeypatch, session):
    from app.llm import LLMUnavailable

    async def dead(sess, message):
        raise LLMUnavailable("down")
    monkeypatch.setattr(react_graph, "extract", dead)
    fake, _ = scripted("THOUGHT: t.\nFINAL: Tell me more about the data.\n")
    monkeypatch.setattr(react_graph, "llm_stream", fake)
    em = Emitter()
    reply = await run_turn(session, em)
    assert "Tell me more about the data." in reply
