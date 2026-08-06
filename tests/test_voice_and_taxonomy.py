from app import voice
from app.taxonomy import (
    DIMENSIONS,
    SLOTS,
    SLOTS_BY_KEY,
    CORE_KEYS_BY_DIMENSION,
    taxonomy_digest,
)


# --------------------------------------------------------------------- voice
def test_em_dash_is_removed_and_gate_passes():
    out = voice.gate("We build systems — grounded ones — that abstain.")
    assert "—" not in out
    assert voice.violations(out) == []


def test_vertical_bars_are_removed():
    assert "|" not in voice.gate("Data | Information | Business")


def test_en_dash_and_minus_are_removed():
    assert voice.violations(voice.clean("2020 – 2024 and 5 − 3")) == []


def test_clean_is_idempotent():
    src = "One — two | three – four"
    once = voice.clean(src)
    assert voice.clean(once) == once


def test_compound_hyphens_survive_at_page_level():
    assert "real-time" in voice.clean("we do real-time ingestion")


def test_email_level_strips_separator_hyphens_but_keeps_compounds():
    out = voice.clean("role-based access - the important part", voice.EMAIL)
    assert "role-based" in out
    assert " - " not in out


def test_email_level_strips_dash_bullets():
    out = voice.clean("- first point\n- second point", voice.EMAIL)
    assert not out.lstrip().startswith("-")
    assert voice.violations(out, voice.EMAIL) == []


def test_gate_returns_clean_text_unchanged_in_substance():
    assert voice.gate("Plain clean copy with no banned marks.") == \
        "Plain clean copy with no banned marks."


# ------------------------------------------------------------------ taxonomy
def test_the_four_confirmed_dimensions_are_present():
    assert set(DIMENSIONS) == {"data", "information", "business", "mission"}


def test_slot_keys_are_unique():
    keys = [s.key for s in SLOTS]
    assert len(keys) == len(set(keys))


def test_cobit_information_quality_has_its_fifteen_criteria():
    info = [s for s in SLOTS if s.dimension == "information"]
    assert len(info) == 15
    groups = {}
    for s in info:
        groups.setdefault(s.group, []).append(s.key)
    assert len(groups["Intrinsic"]) == 4
    assert len(groups["Contextual"]) == 9
    assert len(groups["Security"]) == 2


def test_data_dimension_carries_the_five_vs_plus_shape():
    data = {s.key for s in SLOTS if s.dimension == "data"}
    assert {"volume", "velocity", "variety", "veracity", "value"} <= data
    assert {"data_types", "data_sources", "data_processing", "data_consumers"} <= data


def test_business_and_mission_match_the_confirmed_spec():
    assert {s.key for s in SLOTS if s.dimension == "business"} == \
        {"actors", "outcomes", "constraints"}
    assert {s.key for s in SLOTS if s.dimension == "mission"} == {"telos", "refusals"}


def test_every_dimension_has_core_slots_so_coverage_is_meaningful():
    for d in DIMENSIONS:
        assert CORE_KEYS_BY_DIMENSION[d], f"{d} has no core slots"


def test_every_slot_states_why_it_matters():
    for s in SLOTS:
        assert s.why.strip(), f"{s.key} has no why"
        assert s.probe.strip(), f"{s.key} has no probe"


def test_digest_mentions_every_slot():
    digest = taxonomy_digest()
    for key in SLOTS_BY_KEY:
        assert key in digest
