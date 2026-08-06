"""Streaming must not mangle the copy on its way to the browser.

Cleaning a delta in isolation ate the spaces around chunk boundaries and shipped
"They'vedescribeda goal" to the page, so the transform now runs over the whole
section body and these tests pin that behaviour at hostile chunk sizes.
"""

import pytest

from app import voice
from app.react_parser import ReActStreamParser


def stream(text, size, transform=voice.clean_stream):
    p = ReActStreamParser(transform=transform)
    thought, final = [], []
    for i in range(0, len(text), size):
        for ev in p.feed(text[i:i + size]):
            (thought if ev.kind == "thought_delta" else final).append(ev.text)
    for ev in p.close():
        (thought if ev.kind == "thought_delta" else final).append(ev.text)
    return "".join(thought), "".join(final)


SRC = ("THOUGHT: They named claims data across forty payers, so variety is implied.\n"
       "FINAL: Who decides today that a claim is wrong, and how do they find out?\n")


@pytest.mark.parametrize("size", [1, 2, 3, 5, 11, 29, 500])
def test_words_keep_their_spaces_at_every_chunk_size(size):
    thought, final = stream(SRC, size)
    assert thought.strip() == \
        "They named claims data across forty payers, so variety is implied."
    assert final.strip() == \
        "Who decides today that a claim is wrong, and how do they find out?"


@pytest.mark.parametrize("size", [1, 2, 3, 7, 40])
def test_em_dashes_become_a_single_comma_not_a_floating_one(size):
    src = "THOUGHT: t.\nFINAL: The goal — predicting denial — is clear.\n"
    _, final = stream(src, size)
    assert final.strip() == "The goal, predicting denial, is clear."
    assert " , " not in final
    assert voice.violations(final) == []


@pytest.mark.parametrize("size", [1, 4, 13])
def test_vertical_bars_are_replaced_in_the_stream(size):
    src = "THOUGHT: t.\nFINAL: Data | information | business.\n"
    _, final = stream(src, size)
    assert voice.violations(final) == []
    assert "Data. information. business." in final


@pytest.mark.parametrize("size", [1, 6, 17])
def test_markers_still_never_leak_when_a_transform_is_active(size):
    thought, final = stream(SRC, size)
    for blob in (thought, final):
        assert "THOUGHT" not in blob and "FINAL" not in blob


def test_clean_stream_is_prefix_stable():
    """Emission relies on this: transforming a longer string must not rewrite the
    already emitted prefix, or the browser receives text out of order."""
    full = "The goal — predicting denial — is clear and worth doing."
    out_full = voice.clean_stream(full)
    for i in range(1, len(full)):
        out_part = voice.clean_stream(full[:i])
        keep = max(0, len(out_part) - 3)      # tolerate the live boundary
        assert out_full.startswith(out_part[:keep])


def test_clean_stream_preserves_leading_and_trailing_space():
    assert voice.clean_stream(" middle ") == " middle "
