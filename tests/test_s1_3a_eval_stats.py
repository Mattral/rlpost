"""Closed forms for the evaluation statistics. CPU. No models.

The length covariate is the token gap divided by its sample standard
deviation, divisor n - 1. It is not mean-centered. The intercept is the
fitted win at equal length.

The Bernoulli coverage check uses 200 prompts, 100 trials, and 10000
resamples of a fair coin. The local generator seed is 11. Coverage of
the 95% percentile interval must sit in [0.85, 0.99].
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch

from rlpost.eval_stats import (
    _student_t_cdf,
    length_controlled_win_rate,
    paired_bootstrap_ci,
    tost_equivalence,
    win_rate,
)

# Bernoulli coverage. Stated here so the assertion and the docstring match.
_COVERAGE_PROMPTS = 200
_COVERAGE_TRIALS = 100
_COVERAGE_RESAMPLES = 10_000
_COVERAGE_P = 0.5
_COVERAGE_SEED = 11
_COVERAGE_LOW = 0.85
_COVERAGE_HIGH = 0.99


def _rng_snapshot() -> tuple[object, tuple[object, ...], torch.Tensor]:
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return (
        random.getstate(),
        (kind, keys.copy(), pos, has_gauss, cached),
        torch.get_rng_state().clone(),
    )


def _rng_unchanged(before: tuple[object, tuple[object, ...], torch.Tensor]) -> bool:
    py, np_state, torch_state = _rng_snapshot()
    old_py, old_np, old_torch = before
    kind, keys, pos, has_gauss, cached = np_state
    same_np = (
        py == old_py
        and kind == old_np[0]
        and np.array_equal(keys, old_np[1])
        and pos == old_np[2]
        and has_gauss == old_np[3]
        and cached == old_np[4]
    )
    return bool(same_np and torch.equal(torch_state, old_torch))


def test_all_ties_are_one_half() -> None:
    result = win_rate([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [False, False, False])
    assert result.win_rate == 0.5
    assert result.tie_rate == 1.0
    assert result.identical_rate == 0.0
    assert result.contribution == (0.5, 0.5, 0.5)


def test_policy_always_better_is_one() -> None:
    result = win_rate([2.0, 3.0, 4.0], [0.0, 0.0, 0.0], [False, False, False])
    assert result.win_rate == 1.0
    assert result.tie_rate == 0.0
    assert result.identical_rate == 0.0
    assert result.contribution == (1.0, 1.0, 1.0)


def test_identical_strings_tie_when_the_scores_differ() -> None:
    result = win_rate([5.0, 0.0], [0.0, 2.0], [True, False])
    assert result.contribution == (0.5, 0.0)
    assert result.win_rate == 0.25
    assert result.identical_rate == 0.5
    assert result.tie_rate == 0.5


def test_length_only_win_has_intercept_one_half_and_a_different_raw_rate() -> None:
    # Two lengths, symmetric around 0. The line through (2, 1) and
    # (-2, 0) crosses 0.5 at equal length. Three of the four rows are
    # the long win, so the raw rate is 0.75.
    scores_policy = [1.0, 1.0, 1.0, 0.0]
    scores_baseline = [0.0, 0.0, 0.0, 1.0]
    identical = [False, False, False, False]
    length_policy = [3, 3, 3, 1]
    length_baseline = [1, 1, 1, 3]
    raw = win_rate(scores_policy, scores_baseline, identical)
    fitted = length_controlled_win_rate(
        scores_policy,
        scores_baseline,
        identical,
        length_policy,
        length_baseline,
    )
    difference = np.array([2.0, 2.0, 2.0, -2.0])
    scale = float(difference.std(ddof=1))
    assert raw.win_rate == 0.75
    assert fitted.intercept == 0.5
    assert fitted.slope == pytest.approx(0.25 * scale)
    assert fitted.fraction_abs_d_below_quarter_sd == 0.0
    assert fitted.intercept != raw.win_rate


def test_length_independent_win_keeps_the_raw_rate() -> None:
    scores_policy = [2.0, 2.0, 2.0, 2.0]
    scores_baseline = [0.0, 0.0, 0.0, 0.0]
    identical = [False, False, False, False]
    fitted = length_controlled_win_rate(
        scores_policy,
        scores_baseline,
        identical,
        [5, 1, 4, 2],
        [1, 5, 2, 4],
    )
    assert fitted.slope == 0.0
    assert fitted.intercept == 1.0
    assert fitted.intercept == win_rate(scores_policy, scores_baseline, identical).win_rate


def test_constant_length_raises() -> None:
    with pytest.raises(ValueError, match="constant"):
        length_controlled_win_rate(
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [False, False, False],
            [4, 4, 4],
            [1, 1, 1],
        )


def test_student_t_cdf_matches_the_df2_and_cauchy_closed_forms() -> None:
    for t in (0.0, 0.5, 1.0, 2.0, 10.0):
        closed = 0.5 + 0.5 * t / math.sqrt(t * t + 2.0)
        assert _student_t_cdf(t, 2) == pytest.approx(closed, abs=1e-12)
        assert _student_t_cdf(-t, 2) == pytest.approx(1.0 - closed, abs=1e-12)
    assert _student_t_cdf(1.0, 1) == pytest.approx(0.75, abs=1e-12)
    assert _student_t_cdf(0.0, 5) == 0.5


def test_tost_point_mass_and_a_df2_interval() -> None:
    inside = tost_equivalence([0.01, 0.01, 0.01], 0.1)
    assert inside.sd == 0.0
    assert inside.equivalent is True
    assert inside.ci_low == inside.ci_high == inside.mean
    assert not math.isnan(inside.p_lower)

    outside = tost_equivalence([0.2, 0.2, 0.2], 0.1)
    assert outside.equivalent is False
    assert outside.p_upper == 1.0

    diffs = np.array([0.01, -0.02, 0.005])
    margin = 0.05
    result = tost_equivalence(diffs, margin)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(3.0)
    # df = 2. The 0.95 quantile inverts 1/2 + (1/2) t / sqrt(t^2 + 2).
    critical = math.sqrt(2.0 * 0.9 * 0.9 / (1.0 - 0.9 * 0.9))
    assert result.df == 2
    assert result.mean == pytest.approx(mean)
    assert result.sd == pytest.approx(sd)
    assert result.ci_low == pytest.approx(mean - critical * se, abs=1e-10)
    assert result.ci_high == pytest.approx(mean + critical * se, abs=1e-10)
    assert result.p_lower == pytest.approx(1.0 - _student_t_cdf((mean + margin) / se, 2))
    assert result.p_upper == pytest.approx(_student_t_cdf((mean - margin) / se, 2))
    ci_inside = result.ci_low > -margin and result.ci_high < margin
    assert result.equivalent is ci_inside


def test_bootstrap_shares_prompt_indexes_and_reports_seed_sd() -> None:
    values = np.arange(60, dtype=np.float64).reshape(3, 20)
    before = _rng_snapshot()
    report = paired_bootstrap_ci(values, n_resamples=1000, seed=7)
    assert _rng_unchanged(before)
    generator = np.random.default_rng(7)
    index = generator.integers(0, 20, size=(1000, 20))
    for seed_index, interval in enumerate(report.seeds):
        means = values[seed_index, index].mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        assert interval.value == float(values[seed_index].mean())
        assert interval.ci_low == float(low)
        assert interval.ci_high == float(high)
    points = values.mean(axis=1)
    assert report.pooled_mean == float(points.mean())
    assert report.seed_sd == float(points.std(ddof=1))
    assert report.n_resamples == 1000
    again = paired_bootstrap_ci(values, n_resamples=1000, seed=7)
    assert again.seeds == report.seeds
    other = paired_bootstrap_ci(values, n_resamples=1000, seed=8)
    assert other.seeds != report.seeds


def test_bootstrap_coverage_on_a_known_bernoulli() -> None:
    """100 trials, 200 prompts, p = 0.5, 10000 resamples, seed 11.

    The 95% percentile interval should cover the true mean on between
    85% and 99% of the trials.
    """
    generator = np.random.default_rng(_COVERAGE_SEED)
    covered = 0
    for _ in range(_COVERAGE_TRIALS):
        draw = generator.integers(0, 2, size=_COVERAGE_PROMPTS)
        interval = paired_bootstrap_ci(
            draw,
            n_resamples=_COVERAGE_RESAMPLES,
            seed=int(generator.integers(0, 2**31 - 1)),
        )
        assert interval.seed_sd is None
        assert len(interval.seeds) == 1
        seed_interval = interval.seeds[0]
        if seed_interval.ci_low <= _COVERAGE_P <= seed_interval.ci_high:
            covered += 1
    coverage = covered / _COVERAGE_TRIALS
    assert _COVERAGE_LOW <= coverage <= _COVERAGE_HIGH, coverage
