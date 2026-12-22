"""The S1.1 results file is labeled, and carried-over numbers stay in ROADMAP."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.s1_1_rm_heldout import (
    CARRIED,
    RECOMPUTED,
    assemble,
    assert_labeled,
    dumps,
    paired_intervals,
    preference_agreement,
    quote_violations,
    unwrap,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "s1.1-rm-heldout.json"


def _document() -> dict:
    loaded = json.loads(RESULTS.read_text())
    assert isinstance(loaded, dict)
    return loaded


def test_results_round_trip_and_every_field_is_labeled() -> None:
    document = assemble(None, RESULTS)
    assert_labeled(document)
    assert dumps(document) + "\n" == RESULTS.read_text()
    assert quote_violations(ROOT, document) == []


def test_preference_agreement_is_the_same_completion() -> None:
    document = _document()
    note = document["paired_comparison"]["preference_agreement"]["note"]["value"]
    assert note == "The two scorers prefer the same completion (188/256)."
    assert "HH label" not in RESULTS.read_text()
    assert "HH label" not in (ROOT / "docs" / "PREREGISTRATION.md").read_text()


def test_paired_intervals_come_from_the_stored_bits() -> None:
    document = _document()
    grm = document["models"][0]["chosen_wins"]["value"]
    sky = document["models"][1]["chosen_wins"]["value"]
    import numpy as np

    intervals = paired_intervals(np.asarray(grm, dtype=np.int8), np.asarray(sky, dtype=np.int8))
    point, lo, hi = intervals["difference"]
    assert point == 0.0390625
    assert lo == -0.0234375
    assert hi == 0.1015625
    assert unwrap(document["paired_comparison"]["includes_zero"]) is True
    agree, note = preference_agreement(
        np.asarray(grm, dtype=np.int8), np.asarray(sky, dtype=np.int8)
    )
    assert agree == 188
    assert note.endswith("(188/256).")
    assert document["models"][0]["accuracy"]["provenance"] == RECOMPUTED
    assert document["models"][0]["pearson_char"]["provenance"] == CARRIED
    assert document["models"][2]["n_chosen_wins"]["provenance"] == CARRIED
