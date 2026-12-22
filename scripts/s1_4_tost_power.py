"""Power of the pre-registered DPO match claim.

The estimand is the paired win-rate difference, a stand-in for the
length-controlled difference. Length control is not simulated.

Run from the repository root:

    python scripts/s1_4_tost_power.py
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


def _paired_differences(
    rng: np.random.Generator,
    n_prompts: int,
    discordance: float,
    seed_sd: float,
) -> np.ndarray:
    """Seed-level paired differences, shape ``(replicates, n_seeds)``.

    Each prompt contributes -1, 0, or +1. The discordance rate is the
    probability of a non-zero contribution. At a true difference of 0 the
    two non-zero directions are equally likely. An independent normal
    shift with the given SD is then added to each seed.
    """
    n_discordant = rng.binomial(n_prompts, discordance, size=(REPLICATES, N_SEEDS))
    n_plus = rng.binomial(n_discordant, 0.5)
    prompt_mean = (2 * n_plus - n_discordant) / n_prompts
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
    """Replicates where the three-seed 95% lower bound is above 0.5."""
    wins = rng.binomial(n_prompts, 0.5 + lift, size=(REPLICATES, N_SEEDS))
    rates = wins / n_prompts + rng.normal(0.0, seed_sd, size=(REPLICATES, N_SEEDS))
    mean = rates.mean(axis=1)
    sd = rates.std(axis=1, ddof=1)
    lower = mean - t_crit * sd / np.sqrt(N_SEEDS)
    return int(((mean > 0.5) & (lower > 0.5)).sum())


def _propose(cells: list[dict[str, object]]) -> dict[str, object]:
    planning = [
        cell
        for cell in cells
        if cell["discordance"] == PLANNING_DISCORDANCE and cell["seed_sd"] == PLANNING_SEED_SD
    ]
    meeting = [cell for cell in planning if int(cell["n_equivalent"]) / REPLICATES >= TARGET_POWER]
    if meeting:
        chosen = min(meeting, key=lambda cell: (cell["margin"], cell["n_prompts"]))
        target_met = True
    else:
        chosen = min(
            planning,
            key=lambda cell: (-int(cell["n_equivalent"]), cell["margin"], cell["n_prompts"]),
        )
        target_met = False
    return {
        "margin": chosen["margin"],
        "n_prompts": chosen["n_prompts"],
        "discordance": PLANNING_DISCORDANCE,
        "seed_sd": PLANNING_SEED_SD,
        "n_equivalent": chosen["n_equivalent"],
        "replicates": REPLICATES,
        "target_power": TARGET_POWER,
        "target_met": target_met,
        "rule": (
            "Planning slice: true difference 0, discordance "
            f"{PLANNING_DISCORDANCE}, seed SD {PLANNING_SEED_SD}. "
            "If any cell on that slice declares equivalence on at least "
            f"{TARGET_POWER} of replicates, pick the smallest margin, then "
            "the smallest prompt count. Otherwise pick the most equivalent "
            "calls, then the smallest margin, then the smallest prompt count."
        ),
    }


def _detectable_lift(claim1: list[dict[str, object]], n_prompts: int) -> float | None:
    hits = [
        cell
        for cell in claim1
        if cell["n_prompts"] == n_prompts
        and cell["seed_sd"] == PLANNING_SEED_SD
        and int(cell["n_claim_holds"]) / REPLICATES >= TARGET_POWER
    ]
    if not hits:
        return None
    return float(min(hits, key=lambda cell: float(cell["lift"]))["lift"])


def build_document(rng: np.random.Generator | None = None) -> dict[str, object]:
    """One full grid. The default generator is ``default_rng(20261222)``."""
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    t_tost = t_quantile_df2(0.95)
    t_claim1 = t_quantile_df2(0.975)
    cells: list[dict[str, object]] = []
    for seed_sd in SEED_SDS:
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
    claim1: list[dict[str, object]] = []
    for seed_sd in SEED_SDS:
        for n_prompts in N_PROMPTS:
            for lift in LIFTS:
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
    proposal = _propose(cells)
    detectable = _detectable_lift(claim1, int(proposal["n_prompts"]))
    expected_rows = [
        row
        for row in claim1
        if row["lift"] == EXPECTED_LIFT
        and row["n_prompts"] == proposal["n_prompts"]
        and row["seed_sd"] == PLANNING_SEED_SD
    ]
    per_run_hours = MINUTES_PER_RUN / 60.0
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
                "No run in this repository estimates them."
            ),
            "replicates": REPLICATES,
            "rng": "numpy.random.default_rng",
            "rng_seed": RNG_SEED,
            "estimand": (
                "Paired win-rate difference. Each prompt is -1, 0, or +1. "
                "This stands in for the length-controlled difference. "
                "The logistic length-control fit is not simulated."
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
                "training slice. Not a measured win-rate."
            ),
            "colab_l4_units_per_hour": COLAB_UNITS_PER_HOUR,
            "colab_l4_units_per_hour_status": "unverified",
            "colab_note": (
                "Google does not publish an L4 compute-unit rate, and this "
                "repository has not read a Colab balance. 2.0 units per hour "
                "is an assumption."
            ),
        },
        "cells": cells,
        "claim1_cells": claim1,
        "proposal": proposal,
        "claim1": {
            "expected_lift": EXPECTED_LIFT,
            "n_prompts": proposal["n_prompts"],
            "seed_sd": PLANNING_SEED_SD,
            "n_claim_holds": expected_rows[0]["n_claim_holds"],
            "replicates": REPLICATES,
            "detectable_lift": detectable,
            "detectable_rule": (
                "Smallest simulated lift whose claim-1 rate is at least "
                "0.8 at the proposed prompt count and seed SD 0.01."
            ),
        },
        "budget": {
            "steps_per_run": STEPS_PER_RUN,
            "steps_total": STEPS_PER_RUN * RUNS,
            "runs": RUNS,
            "minutes_per_run": MINUTES_PER_RUN,
            "minutes_total_if_every_run_hits_the_stop": MINUTES_PER_RUN * RUNS,
            "colab_l4_units_per_hour": COLAB_UNITS_PER_HOUR,
            "colab_l4_units_per_hour_status": "unverified",
            "units_per_run_at_the_stop": per_run_hours * COLAB_UNITS_PER_HOUR,
            "units_total_if_every_run_hits_the_stop": (RUNS * per_run_hours * COLAB_UNITS_PER_HOUR),
        },
    }


def dumps(document: dict[str, object]) -> str:
    return json.dumps(document, indent=2) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="results JSON path")
    args = parser.parse_args(argv)
    document = build_document()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(document))
    proposal = document["proposal"]
    claim1 = document["claim1"]
    print(
        f"propose M={proposal['margin']} n={proposal['n_prompts']} "
        f"equivalent {proposal['n_equivalent']}/{REPLICATES} "
        f"target_met={proposal['target_met']}",
        flush=True,
    )
    print(
        f"claim1 lift {claim1['expected_lift']} holds "
        f"{claim1['n_claim_holds']}/{REPLICATES} "
        f"detectable_lift={claim1['detectable_lift']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
