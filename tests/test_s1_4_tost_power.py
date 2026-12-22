"""The TOST power file is the script's output, and a wide CI is not equivalence."""

from __future__ import annotations

from pathlib import Path

from scripts.s1_4_tost_power import (
    build_document,
    dumps,
    interval_call,
    t_quantile_df2,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "s1.4-tost-power.json"
PREREG = ROOT / "docs" / "PREREGISTRATION.md"


def test_df2_quantile_inverts_the_closed_form() -> None:
    for probability in (0.95, 0.975):
        value = t_quantile_df2(probability)
        cdf = 0.5 + 0.5 * value / (value * value + 2.0) ** 0.5
        assert abs(cdf - probability) < 1e-12


def test_a_ci_wider_than_the_margin_is_not_equivalence() -> None:
    critical = t_quantile_df2(0.95)
    assert interval_call(0.0, 0.0, 0.05, critical) == "equivalent"
    assert interval_call(0.0, 0.1, 0.05, critical) == "inconclusive (underpowered)"
    assert interval_call(0.06, 0.0, 0.05, critical) == "match claim fails"
    sd = 0.02 * (3.0**0.5) / critical
    assert interval_call(0.04, sd, 0.05, critical) == "inside M, equivalence not shown"
    assert interval_call(0.2, 0.1, 0.05, critical) == "fails, inconclusive (underpowered)"


def test_results_file_matches_the_script() -> None:
    document = build_document()
    assert dumps(document) == RESULTS.read_text()
    proposal = document["proposal"]
    assert proposal["margin"] == 0.05
    assert proposal["n_prompts"] == 4000
    assert proposal["n_equivalent"] == 6210
    assert proposal["target_met"] is False
    claim1 = document["claim1"]
    assert claim1["expected_lift"] == 0.05
    assert claim1["n_claim_holds"] == 9033
    assert claim1["detectable_lift"] == 0.05
    assert document["budget"]["colab_l4_units_per_hour_status"] == "unverified"
    assert "APPROVED" not in RESULTS.read_text()
    assert "APPROVED" not in PREREG.read_text()
