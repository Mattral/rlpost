"""Sensitivity table for a future DPO equivalence claim.

The estimand is the paired win-rate difference, a stand-in for the
length-controlled difference. A prompt contributes 1, 0.5, or 0.
Ties and identical completions count 0.5, once. The identical-output
rate is reported beside the win-rate and is not simulated. No tie
rate has been measured, so the planning draw uses 0 and 1. The
planning win-rate 0.55 is the mean under that convention. Length
control is not simulated. This script proposes no margin and no
prompt count. After pilot S1.3b, re-run with the measured seed SD
and the measured lift:

    python scripts/s1_4_tost_power.py --seed-sd SEED_SD --lift LIFT

The default run writes the pre-pilot table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_SEEDS = 3
REPLICATES = 10_000
RNG_SEED = 20261222
MARGINS = (0.02, 0.03, 0.05)
N_PROMPTS = (1000, 2000, 4000)
DISCORDANCE_RATES = (0.2, 0.3, 0.5)
SEED_SDS = (0.0, 0.01, 0.02)
LIFTS = (0.02, 0.03, 0.05, 0.08, 0.10)
PLANNING_DISCORDANCE = 0.5
PLANNING_SEED_SD = 0.01
TARGET_POWER = 0.8
EXPECTED_LIFT = 0.05
STEPS_PER_RUN = 32
RUNS = 6
MINUTES_PER_RUN = 90
COLAB_UNITS_PER_HOUR = 2.0
TOTAL_UNITS = 36.0
DEFAULT_OUT = Path("benchmarks/results/s1.4-tost-power.json")


def t_quantile_df2(probability: float) -> float:
    """Student-t quantile at ``probability``, two degrees of freedom.

    The df=2 CDF is ``1/2 + (1/2) * t / sqrt(t^2 + 2)``.
    """
    if not 0.5 < probability < 1.0:
        raise ValueError(probability)
    c = 2.0 * probability - 1.0
    return ((2.0 * c * c) / (1.0 - c * c)) ** 0.5


def interval_call(mean: float, sd: float, margin: float, t_crit: float) -> str:
    """One replicate of the match claim.

    A CI wider than ``margin`` is ``inconclusive (underpowered)`` and is
    not equivalence. Equivalence also requires the interval inside
    ``[-margin, margin]``.
    """
    half = t_crit * sd / (N_SEEDS**0.5)
    width = 2.0 * half
    lo = mean - half
    hi = mean + half
    point_outside = abs(mean) > margin
    if width > margin:
        if point_outside:
            return "fails, inconclusive (underpowered)"
        return "inconclusive (underpowered)"
    if lo > -margin and hi < margin:
        return "equivalent"
    if point_outside:
        return "match claim fails"
    return "inside M, equivalence not shown"


def win_rate(n_win: np.ndarray | int, n_tie: np.ndarray | int, n_prompts: int) -> np.ndarray:
    """Win-rate with ties and identical completions counted at 0.5.

    A strict win counts 1 and a strict loss counts 0. A tie counts 0.5.
    An identical completion is a tie when the scorer is a function of
    the text, so it counts 0.5 once and is not added again. The
    denominator is every prompt. The identical-output rate is a separate
    report and is not an input here.
    """
    return (n_win + 0.5 * n_tie) / n_prompts


def _paired_differences(
    rng: np.random.Generator,
    n_prompts: int,
    discordance: float,
    seed_sd: float,
) -> np.ndarray:
    """Seed-level paired differences, shape ``(replicates, n_seeds)``.

    Each side's contribution is 1, 0.5, or 0, and the paired value is
    ours minus TRL. No tie rate has been measured, so the tie count on
    each side is 0 and the difference is -1, 0, or +1. The discordance
    rate is the probability of a non-zero contribution. At a true
    difference of 0 the two non-zero directions are equally likely. An
    independent normal shift with the given SD is then added to each
    seed. A dummy tie draw is not taken: it would move later cells
    without a measured rate.
    """
    n_discordant = rng.binomial(n_prompts, discordance, size=(REPLICATES, N_SEEDS))
    n_plus = rng.binomial(n_discordant, 0.5)
    # Tie count is 0 on both sides, so the signed count is n_plus minus
    # the other discordant direction. One division keeps the old draw.
    prompt_mean = win_rate(2 * n_plus - n_discordant, 0, n_prompts)
    shift = rng.normal(0.0, seed_sd, size=prompt_mean.shape)
    return prompt_mean + shift


def _match_counts(deltas: np.ndarray, margin: float, t_crit: float) -> dict[str, int]:
    mean = deltas.mean(axis=1)
    sd = deltas.std(axis=1, ddof=1)
    half = t_crit * sd / np.sqrt(N_SEEDS)
    width = 2.0 * half
    inside = (mean - half > -margin) & (mean + half < margin)
    wider = width > margin
    equivalent = inside & ~wider
    return {
        "n_equivalent": int(equivalent.sum()),
        "n_tost_inside": int(inside.sum()),
        "n_wider_than_margin": int(wider.sum()),
        "n_point_outside_margin": int((np.abs(mean) > margin).sum()),
    }


def _claim1_holds(
    rng: np.random.Generator,
    n_prompts: int,
    lift: float,
    seed_sd: float,
    t_crit: float,
) -> int:
    """Replicates where the three-seed 95% lower bound is above 0.5.

    The rate is ``win_rate`` with a tie count of 0. No tie rate has
    been measured. The mean ``0.5 + lift`` is the planning win-rate
    under the 0.5 convention, so lift 0.05 is the planning value 0.55.
    """
    wins = rng.binomial(n_prompts, 0.5 + lift, size=(REPLICATES, N_SEEDS))
    rates = win_rate(wins, 0, n_prompts) + rng.normal(0.0, seed_sd, size=(REPLICATES, N_SEEDS))
    mean = rates.mean(axis=1)
    sd = rates.std(axis=1, ddof=1)
    lower = mean - t_crit * sd / np.sqrt(N_SEEDS)
    return int(((mean > 0.5) & (lower > 0.5)).sum())


def _proposal(cells: list[dict[str, object]], *, seed_sd: float, lift: float) -> dict[str, object]:
    """Eligibility only. This script does not adopt a margin."""
    planning = [
        cell
        for cell in cells
        if cell["discordance"] == PLANNING_DISCORDANCE and cell["seed_sd"] == seed_sd
    ]
    at_target = [
        cell for cell in planning if int(cell["n_equivalent"]) / REPLICATES >= TARGET_POWER
    ]
    max_eligible = lift / 5.0
    eligible = [cell for cell in at_target if float(cell["margin"]) <= max_eligible]
    eligible_rows = [
        {
            "margin": cell["margin"],
            "n_prompts": cell["n_prompts"],
            "n_equivalent": cell["n_equivalent"],
        }
        for cell in sorted(
            eligible, key=lambda cell: (float(cell["margin"]), int(cell["n_prompts"]))
        )
    ]
    return {
        "margin": None,
        "n_prompts": None,
        "discordance": PLANNING_DISCORDANCE,
        "seed_sd": seed_sd,
        "replicates": REPLICATES,
        "target_power": TARGET_POWER,
        "planning_cells": len(planning),
        "planning_cells_at_target": len(at_target),
        "lift_for_the_margin_rule": lift,
        "max_eligible_margin": max_eligible,
        "eligible_cells": len(eligible_rows),
        "eligible": eligible_rows,
        "rule": (
            "No margin and no held-out prompt count are proposed before pilot "
            "S1.3b. After the pilot, re-run this script with the measured seed "
            "SD and the measured mean lift. A margin is eligible only when its "
            f"equivalence rate is at least {TARGET_POWER} and the margin is at "
            "most one fifth of that lift. planning_cells_at_target and "
            "eligible_cells count those cells. This script does not adopt a margin."
        ),
    }


def _detectable_lift(
    claim1: list[dict[str, object]], n_prompts: int, seed_sd: float
) -> float | None:
    hits = [
        cell
        for cell in claim1
        if cell["n_prompts"] == n_prompts
        and cell["seed_sd"] == seed_sd
        and int(cell["n_claim_holds"]) / REPLICATES >= TARGET_POWER
    ]
    if not hits:
        return None
    return float(min(hits, key=lambda cell: float(cell["lift"]))["lift"])


def _claim1_report(
    claim1: list[dict[str, object]], *, seed_sd: float, lift: float
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for n_prompts in N_PROMPTS:
        holds = [
            row["n_claim_holds"]
            for row in claim1
            if row["n_prompts"] == n_prompts and row["seed_sd"] == seed_sd and row["lift"] == lift
        ]
        rows.append(
            {
                "n_prompts": n_prompts,
                "seed_sd": seed_sd,
                "detectable_lift": _detectable_lift(claim1, n_prompts, seed_sd),
                "n_claim_holds_at_expected_lift": holds[0] if holds else None,
            }
        )
    return {
        "expected_lift": lift,
        "expected_lift_note": (
            "Planning assumption for 32 optimizer steps on the 1024-row "
            "training slice. Not a measured win-rate. No prompt count is proposed."
        ),
        "seed_sd": seed_sd,
        "by_prompt_count": rows,
        "detectable_rule": (
            "Smallest simulated lift whose claim-1 rate is at least 0.8 at "
            "that prompt count and this seed SD. No prompt count is proposed."
        ),
    }


def _append_match_cells(
    rng: np.random.Generator,
    cells: list[dict[str, object]],
    seed_sds: tuple[float, ...] | list[float],
    t_tost: float,
) -> None:
    """Same nest as the locked grid: seed SD, discordance, prompt count, margin."""
    for seed_sd in seed_sds:
        for discordance in DISCORDANCE_RATES:
            for n_prompts in N_PROMPTS:
                deltas = _paired_differences(rng, n_prompts, discordance, seed_sd)
                for margin in MARGINS:
                    counts = _match_counts(deltas, margin, t_tost)
                    cells.append(
                        {
                            "margin": margin,
                            "n_prompts": n_prompts,
                            "discordance": discordance,
                            "seed_sd": seed_sd,
                            "seed_variance": seed_sd * seed_sd,
                            "true_difference": 0.0,
                            "replicates": REPLICATES,
                            **counts,
                        }
                    )


def _append_claim1_cells(
    rng: np.random.Generator,
    claim1: list[dict[str, object]],
    seed_sds: tuple[float, ...] | list[float],
    lifts: tuple[float, ...] | list[float],
    t_claim1: float,
) -> None:
    """Same nest as the locked grid: seed SD, prompt count, lift."""
    for seed_sd in seed_sds:
        for n_prompts in N_PROMPTS:
            for lift in lifts:
                n_holds = _claim1_holds(rng, n_prompts, lift, seed_sd, t_claim1)
                claim1.append(
                    {
                        "lift": lift,
                        "win_rate": 0.5 + lift,
                        "n_prompts": n_prompts,
                        "seed_sd": seed_sd,
                        "seed_variance": seed_sd * seed_sd,
                        "replicates": REPLICATES,
                        "n_claim_holds": n_holds,
                    }
                )


def build_document(
    rng: np.random.Generator | None = None,
    *,
    seed_sd: float | None = None,
    lift: float | None = None,
) -> dict[str, object]:
    """One full grid. The default generator is ``default_rng(20261222)``.

    ``seed_sd`` and ``lift`` are the S1.3b measurements. Omitted, they stay
    the planning assumptions. A value outside the locked grid is simulated
    after that grid, so the default document keeps the locked draws.
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    planning_sd = PLANNING_SEED_SD if seed_sd is None else seed_sd
    planning_lift = EXPECTED_LIFT if lift is None else lift
    t_tost = t_quantile_df2(0.95)
    t_claim1 = t_quantile_df2(0.975)
    cells: list[dict[str, object]] = []
    _append_match_cells(rng, cells, SEED_SDS, t_tost)
    claim1: list[dict[str, object]] = []
    _append_claim1_cells(rng, claim1, SEED_SDS, LIFTS, t_claim1)
    # Measured values that are already on the grid do not draw again.
    if planning_sd not in SEED_SDS:
        _append_match_cells(rng, cells, (planning_sd,), t_tost)
        _append_claim1_cells(rng, claim1, (planning_sd,), LIFTS, t_claim1)
    if planning_lift not in LIFTS:
        lift_seeds: tuple[float, ...] | list[float] = (
            SEED_SDS if planning_sd in SEED_SDS else (planning_sd,)
        )
        _append_claim1_cells(rng, claim1, lift_seeds, (planning_lift,), t_claim1)
    proposal = _proposal(cells, seed_sd=planning_sd, lift=planning_lift)
    claim1_report = _claim1_report(claim1, seed_sd=planning_sd, lift=planning_lift)
    training_units = RUNS * (MINUTES_PER_RUN / 60.0) * COLAB_UNITS_PER_HOUR
    return {
        "item": "S1.4-tost-power",
        "kind": "simulation",
        "not_a_measurement": True,
        "assumptions": {
            "n_seeds": N_SEEDS,
            "true_difference": 0.0,
            "margins": list(MARGINS),
            "n_prompts": list(N_PROMPTS),
            "discordance_rates": list(DISCORDANCE_RATES),
            "seed_sds": list(SEED_SDS),
            "seed_variance_note": (
                "Seed-level variance is the square of the seed SD. "
                "The SD values are assumptions: 0, 0.01, and 0.02. "
                "No run in this repository estimates them. Pilot S1.3b "
                "is the run that measures the seed SD."
            ),
            "replicates": REPLICATES,
            "rng": "numpy.random.default_rng",
            "rng_seed": RNG_SEED,
            "estimand": (
                "Paired win-rate difference. A prompt contributes 1, 0.5, "
                "or 0. Ties and identical completions count 0.5, once. "
                "No tie rate has been measured, so the planning draw uses "
                "0 and 1 and the paired difference is -1, 0, or +1. This "
                "stands in for the length-controlled difference. The "
                "least-squares length-control fit is not simulated."
            ),
            "tie_convention": (
                "Ties and identical completions count 0.5 in the win-rate, "
                "once. The denominator is every prompt. The identical-output "
                "rate is reported beside the win-rate and is not a TOST input. "
                "No tie rate has been measured, so the planning draw uses "
                "contributions of 0 and 1. The planning win-rate 0.55 is the "
                "mean under this convention."
            ),
            "t_critical_df2_tost": t_tost,
            "t_critical_df2_claim1": t_claim1,
            "equivalence_rule": (
                "The match interval is the df=2 Student-t 90% interval, "
                "which is TOST at alpha 0.05. Equivalence requires that "
                "interval inside [-M, M] and its width at most M. A wider "
                "interval is inconclusive (underpowered), not equivalent."
            ),
            "planning_discordance": PLANNING_DISCORDANCE,
            "planning_seed_sd": PLANNING_SEED_SD,
            "target_power": TARGET_POWER,
            "expected_dpo_lift": EXPECTED_LIFT,
            "expected_dpo_win_rate": 0.5 + EXPECTED_LIFT,
            "expected_dpo_note": (
                "Planning assumption for 32 optimizer steps on the 1024-row "
                "training slice. The planning win-rate 0.55 is the mean "
                "under the convention that ties and identical completions "
                "count 0.5. No tie rate has been measured, so the draw "
                "uses 0 and 1. Not a measured win-rate. No prompt count "
                "is proposed."
            ),
            "colab_l4_units_per_hour": COLAB_UNITS_PER_HOUR,
            "colab_l4_units_per_hour_status": "unverified",
            "colab_note": (
                "Google does not publish an L4 compute-unit rate, and this "
                "repository has not read a Colab balance. 2.0 units per hour "
                "is an assumption. The cap that uses this rate is "
                "budget.total_units, and it covers training, generation, "
                "and scoring."
            ),
        },
        "cells": cells,
        "claim1_cells": claim1,
        "proposal": proposal,
        "claim1": claim1_report,
        "budget": {
            "steps_per_run": STEPS_PER_RUN,
            "steps_total": STEPS_PER_RUN * RUNS,
            "runs": RUNS,
            "schedule_note": (
                "32 optimizer steps is one run: one trainer and one seed. "
                "192 is the comparison schedule, 3 seeds times 2 trainers "
                "times 32. The schedule is not the cap."
            ),
            "colab_l4_units_per_hour": COLAB_UNITS_PER_HOUR,
            "colab_l4_units_per_hour_status": "unverified",
            "total_units": TOTAL_UNITS,
            "covers": "training, generation, and scoring",
            "hours_at_the_assumed_rate": TOTAL_UNITS / COLAB_UNITS_PER_HOUR,
            "training_units_in_the_36": training_units,
            "generation_and_scoring_units_in_the_36": TOTAL_UNITS - training_units,
            "minutes_behind_the_training_half": MINUTES_PER_RUN,
            "cap_note": (
                "One cap of 36 Colab units covers training, generation, and "
                "scoring. At the unverified rate of 2.0 L4 units per hour, "
                "36 units is 18 hours. Six runs of 90 minutes of training "
                "are 18 units and leave out generation and scoring. The "
                "other 18 units is the allowance for generation and scoring. "
                "The 90-minute figure sizes that split. It is not a separate stop."
            ),
        },
    }


def dumps(document: dict[str, object]) -> str:
    return json.dumps(document, indent=2) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="results JSON path")
    parser.add_argument(
        "--seed-sd",
        type=float,
        default=None,
        help="Measured seed SD from pilot S1.3b. Default: the planning assumption 0.01.",
    )
    parser.add_argument(
        "--lift",
        type=float,
        default=None,
        help="Measured mean lift from pilot S1.3b. Default: the planning assumption 0.05.",
    )
    args = parser.parse_args(argv)
    document = build_document(seed_sd=args.seed_sd, lift=args.lift)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(document))
    proposal = document["proposal"]
    claim1 = document["claim1"]
    print(
        "no margin proposed "
        f"planning_cells_at_target={proposal['planning_cells_at_target']} "
        f"eligible_cells={proposal['eligible_cells']} "
        f"max_eligible_margin={proposal['max_eligible_margin']}",
        flush=True,
    )
    print(
        f"claim1 lift {claim1['expected_lift']} no prompt count proposed",
        flush=True,
    )


if __name__ == "__main__":
    main()
