"""The TOST power file is the script's output, and a wide CI is not equivalence."""

from __future__ import annotations

from pathlib import Path

from scripts.s1_4_tost_power import (
    build_document,
    dumps,
    interval_call,
    t_quantile_df2,
    win_rate,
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


def test_ties_and_identical_completions_count_half() -> None:
    """A tie or an identical completion contributes 0.5, once."""
    assert win_rate(0, 4, 4) == 0.5
    assert win_rate(2, 2, 4) == 0.75
    assert win_rate(4, 0, 4) == 1.0


def test_results_file_matches_the_script() -> None:
    document = build_document()
    assert build_document(seed_sd=0.01, lift=0.05) == document
    assert dumps(document) == RESULTS.read_text()
    assert len(document["cells"]) == 81
    assert len(document["claim1_cells"]) == 45
    proposal = document["proposal"]
    assert proposal["margin"] is None
    assert proposal["n_prompts"] is None
    assert proposal["planning_cells_at_target"] == 0
    assert proposal["eligible_cells"] == 0
    assert proposal["max_eligible_margin"] == 0.01
    planning = [
        cell
        for cell in document["cells"]
        if cell["discordance"] == 0.5
        and cell["seed_sd"] == 0.01
        and cell["margin"] == 0.05
        and cell["n_prompts"] == 4000
    ]
    assert len(planning) == 1
    assert planning[0]["n_equivalent"] == 6210
    assert planning[0]["n_wider_than_margin"] == 3786
    zero_seed = [
        cell
        for cell in document["cells"]
        if cell["discordance"] == 0.5
        and cell["seed_sd"] == 0.0
        and cell["margin"] == 0.05
        and cell["n_prompts"] == 4000
    ]
    assert zero_seed[0]["n_equivalent"] == 8302
    claim1 = document["claim1"]
    assert claim1["expected_lift"] == 0.05
    row = next(item for item in claim1["by_prompt_count"] if item["n_prompts"] == 4000)
    assert row["n_claim_holds_at_expected_lift"] == 9033
    assert row["detectable_lift"] == 0.05
    small_lift = next(
        item
        for item in document["claim1_cells"]
        if item["lift"] == 0.03 and item["n_prompts"] == 4000 and item["seed_sd"] == 0.01
    )
    assert small_lift["n_claim_holds"] == 5790
    assumptions = document["assumptions"]
    assert assumptions["expected_dpo_win_rate"] == 0.55
    assert "0.5" in assumptions["tie_convention"]
    assert "identical" in assumptions["tie_convention"]
    assert "0.55" in assumptions["expected_dpo_note"]
    budget = document["budget"]
    assert budget["colab_l4_units_per_hour_status"] == "unverified"
    assert budget["total_units"] == 36.0
    assert budget["covers"] == "training, generation, and scoring"
    assert "units_per_run_at_the_stop" not in budget
    assert "APPROVED" not in RESULTS.read_text()
    assert "APPROVED" not in PREREG.read_text()
