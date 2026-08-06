"""The parser is what makes the thinking visible, so it is tested hardest.

Chunking is adversarial on purpose: real token streams split markers in the
middle, and a marker rendered as visible content would leak the wire format onto
the page.
"""

import pytest

from app.react_parser import ReActStreamParser


def feed_in_chunks(text, size):
    p = ReActStreamParser()
    events = []
    for i in range(0, len(text), size):
        events += p.feed(text[i:i + size])
    events += p.close()
    return p, events


ACTION_TURN = (
    "THOUGHT: They named claims data across forty payers, so variety and volume are "
    "implied but veracity is unstated.\n"
    "ACTION: record_requirement\n"
    'ACTION_INPUT: {"slot": "variety", "value": "claims from 40 payers", '
    '"confidence": "stated"}\n'
)

FINAL_TURN = (
    "THOUGHT: Veracity is the costly gap here.\n"
    "FINAL: Who decides today that a claim is wrong, and how do they find out?\n"
)


@pytest.mark.parametrize("size", [1, 2, 3, 7, 13, 50, 400])
def test_action_turn_parses_at_every_chunk_size(size):
    p, events = feed_in_chunks(ACTION_TURN, size)
    assert p.has_action
    assert p.action == "record_requirement"
    assert p.action_input == {
        "slot": "variety", "value": "claims from 40 payers", "confidence": "stated"
    }
    assert not p.has_final


@pytest.mark.parametrize("size", [1, 2, 3, 7, 13, 50, 400])
def test_final_turn_parses_at_every_chunk_size(size):
    p, events = feed_in_chunks(FINAL_TURN, size)
    assert p.has_final
    assert p.final.startswith("Who decides today")
    assert not p.has_action


@pytest.mark.parametrize("size", [1, 3, 7, 13])
def test_markers_never_leak_into_streamed_text(size):
    _, events = feed_in_chunks(FINAL_TURN, size)
    thought = "".join(e.text for e in events if e.kind == "thought_delta")
    final = "".join(e.text for e in events if e.kind == "final_delta")
    for blob in (thought, final):
        assert "THOUGHT" not in blob
        assert "FINAL" not in blob
        assert "ACTION" not in blob


@pytest.mark.parametrize("size", [1, 5, 17])
def test_streamed_deltas_reassemble_to_the_section(size):
    _, events = feed_in_chunks(FINAL_TURN, size)
    final = "".join(e.text for e in events if e.kind == "final_delta")
    assert final.strip() == "Who decides today that a claim is wrong, and how do they find out?"


def test_json_args_survive_a_code_fence():
    p = ReActStreamParser()
    p.feed("THOUGHT: t\nACTION: coverage_check\nACTION_INPUT: ```json\n"
           '{"dimension": "data"}\n```')
    p.close()
    assert p.action_input == {"dimension": "data"}


def test_json_args_survive_trailing_prose():
    p = ReActStreamParser()
    p.feed('THOUGHT: t\nACTION: coverage_check\nACTION_INPUT: {"dimension": "data"} '
           "which should tell me what is open")
    p.close()
    assert p.action_input == {"dimension": "data"}


def test_broken_json_yields_none_not_an_exception():
    p = ReActStreamParser()
    p.feed('THOUGHT: t\nACTION: coverage_check\nACTION_INPUT: {dimension: data')
    p.close()
    assert p.action_input is None


def test_lowercase_markers_are_accepted():
    p = ReActStreamParser()
    p.feed("thought: thinking\nfinal: hello there")
    p.close()
    assert p.final == "hello there"


def test_both_shapes_are_detected_when_the_model_breaks_the_format():
    """The graph resolves this in favour of FINAL, because FINAL text has already
    been streamed to the browser by the time we know an ACTION was also present.
    Firing the tool instead would strand a half rendered reply on the page."""
    p = ReActStreamParser()
    p.feed("THOUGHT: t\nACTION: coverage_check\nACTION_INPUT: {}\nFINAL: hi")
    p.close()
    assert p.has_action and p.has_final
