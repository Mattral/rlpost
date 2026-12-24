"""Evaluation statistics. Pure functions. No model, no tokenizer, no dataset.

The win contribution of one prompt is 1 when the policy score is higher,
0 when it is lower, and 0.5 on a tie. An identical completion string is
a tie even when the two scores differ, because a scorer's numbers can
depend on which other rows share its batch.

Length control uses token counts. Let ``d`` be the policy length minus
the baseline length. Let ``s`` be the sample standard deviation of
``d``, divisor ``n - 1``. The covariate is ``z = d / s``. It is not
mean-centered, so ``z = 0`` is equal token length. Least squares fits
``w = a + b z``. ``a`` is the length-controlled win rate, reported
unclipped. It is not forced into ``[0, 1]``. ``b`` is the change in
win per standard deviation of the length gap. The reported fraction
is the share of prompts with ``|d| < 0.25 s``.

The prompt bootstrap draws one index vector and applies it to every
seed. Three seeds are not a bootstrap cluster. The across-seed standard
deviation is the ordinary sample standard deviation of the seed-level
values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Default prompt resamples. The interval is a percentile interval.
DEFAULT_RESAMPLES = 10_000

# |d| below this many sample standard deviations is the near-equal band.
_QUARTER_SD = 0.25


@dataclass(frozen=True)
class WinRate:
    """Mean win contribution, identical-output rate, and tie rate.

    ``contribution`` is one value per prompt, in the input order. A tie
    contributes 0.5. The tie rate is the share of those 0.5 values. An
    identical string is one of them, and it is also in
    ``identical_rate``. It is not added a second time into the win rate.
    """

    win_rate: float
    identical_rate: float
    tie_rate: float
    contribution: tuple[float, ...]


@dataclass(frozen=True)
class LengthControlledWinRate:
    """Least squares of the win on the standardized token-length gap.

    ``intercept`` is the fitted win at equal token length. It is
    reported unclipped. It is not forced into ``[0, 1]``.
    ``slope`` is the fitted change per sample standard deviation of
    ``length_policy - length_baseline``. ``fraction_abs_d_below_quarter_sd``
    is the share of prompts with absolute gap below a quarter of that
    standard deviation.
    """

    intercept: float
    slope: float
    fraction_abs_d_below_quarter_sd: float


@dataclass(frozen=True)
class SeedInterval:
    """One seed's prompt mean and its percentile interval."""

    value: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class PairedBootstrap:
    """Prompt bootstrap. Seeds are paired by a shared index draw.

    ``pooled_mean`` is the unweighted mean of the seed-level values.
    ``seed_sd`` is their sample standard deviation, divisor ``n - 1``,
    when there are at least two seeds. One seed has no across-seed
    standard deviation, so ``seed_sd`` is ``None``. Neither number is a
    bootstrap over seeds.
    """

    seeds: tuple[SeedInterval, ...]
    pooled_mean: float
    seed_sd: float | None
    n_resamples: int
    alpha: float


@dataclass(frozen=True)
class TostResult:
    """Two one-sided t tests that ``mean(diffs)`` lies inside ``(-margin, margin)``.

    ``equivalent`` is true when both one-sided p-values are below
    ``alpha``. That is the closed ``(1 - 2 alpha)`` interval lying
    inside ``(-margin, margin)``. A sample standard deviation of 0 is
    a point mass: the interval is the point, and the result is
    equivalent only when the point is strictly inside the margin.
    This helper does not apply a separate rule that the interval must
    also be narrower than the margin.
    """

    mean: float
    sd: float
    df: int
    margin: float
    alpha: float
    p_lower: float
    p_upper: float
    ci_low: float
    ci_high: float
    equivalent: bool


def _reject_bool(name: str, value: object) -> None:
    if isinstance(value, bool):
        raise TypeError(f"{name} must not be a bool, got {value!r}")


def _as_1d_float(name: str, value: ArrayLike, n: int | None = None) -> NDArray[np.float64]:
    """Finite float vector. A bool is rejected. ``n`` checks the length."""
    _reject_bool(name, value)
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-d array, got shape {array.shape}")
    if n is not None and array.shape[0] != n:
        raise ValueError(f"{name} must have length {n}, got {array.shape[0]}")
    if array.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one row")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must be numeric, got dtype {array.dtype}")
    out = array.astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _as_bool_vector(name: str, value: ArrayLike, n: int) -> NDArray[np.bool_]:
    """Boolean mask of length ``n``. Only bools and 0/1 values are accepted."""
    _reject_bool(name, value)
    array = np.asarray(value)
    if array.shape != (n,):
        raise ValueError(f"{name} must have shape {(n,)}, got {array.shape}")
    if array.dtype == np.bool_:
        return array
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must be boolean, got dtype {array.dtype}")
    numbers = array.astype(np.float64, copy=False)
    if not np.isin(numbers, (0.0, 1.0)).all():
        raise ValueError(f"{name} must be boolean or 0/1")
    return numbers.astype(np.bool_)


def _as_token_counts(name: str, value: ArrayLike, n: int) -> NDArray[np.int64]:
    """Non-negative integer token counts of length ``n``."""
    _reject_bool(name, value)
    array = np.asarray(value)
    if array.shape != (n,):
        raise ValueError(f"{name} must have shape {(n,)}, got {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must be an integer token count, got dtype {array.dtype}")
    out = array.astype(np.int64, copy=False)
    if np.any(out < 0):
        raise ValueError(f"{name} must be >= 0")
    return out


def _positive_int(name: str, value: object) -> int:
    _reject_bool(name, value)
    if isinstance(value, np.generic):
        if not np.issubdtype(type(value), np.integer):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}")
        value = int(value)
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _probability(name: str, value: float) -> float:
    _reject_bool(name, value)
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {value!r}")
    return number


def _contributions(
    score_policy: ArrayLike,
    score_baseline: ArrayLike,
    identical: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    policy = _as_1d_float("score_policy", score_policy)
    n = int(policy.shape[0])
    baseline = _as_1d_float("score_baseline", score_baseline, n)
    same = _as_bool_vector("identical", identical, n)
    contribution = np.full(n, 0.5, dtype=np.float64)
    higher = (policy > baseline) & ~same
    lower = (policy < baseline) & ~same
    contribution[higher] = 1.0
    contribution[lower] = 0.0
    return contribution, same


def win_rate(
    score_policy: ArrayLike,
    score_baseline: ArrayLike,
    identical: ArrayLike,
) -> WinRate:
    """Win rate of the policy scores against the baseline scores.

    A higher policy score contributes 1, a lower score contributes 0,
    and equal scores contribute 0.5. ``identical`` true forces 0.5 on
    that row whatever the scores are. The denominator is every row.
    """
    contribution, same = _contributions(score_policy, score_baseline, identical)
    return WinRate(
        win_rate=float(contribution.mean()),
        identical_rate=float(same.mean()),
        tie_rate=float(np.mean(contribution == 0.5)),
        contribution=tuple(float(value) for value in contribution),
    )


def length_controlled_win_rate(
    score_policy: ArrayLike,
    score_baseline: ArrayLike,
    identical: ArrayLike,
    length_policy: ArrayLike,
    length_baseline: ArrayLike,
) -> LengthControlledWinRate:
    """Intercept of the win on the length gap scaled by its sample sd.

    ``length_policy`` and ``length_baseline`` are token counts. The
    difference ``d`` is policy minus baseline. ``s`` is ``d``'s sample
    standard deviation, divisor ``n - 1``. The regression covariate is
    ``d / s``, not ``(d - mean(d)) / s``. Mean-centering would make the
    intercept equal the raw win rate for every slope. The intercept is
    reported unclipped. It is not forced into ``[0, 1]``. A constant
    ``d``, including fewer than two prompts, raises ``ValueError``.
    It does not return NaN.
    """
    rates = win_rate(score_policy, score_baseline, identical)
    n = len(rates.contribution)
    policy_len = _as_token_counts("length_policy", length_policy, n)
    baseline_len = _as_token_counts("length_baseline", length_baseline, n)
    if n < 2:
        raise ValueError(f"length-controlled win rate needs at least 2 prompts, got {n}")
    difference = policy_len.astype(np.float64) - baseline_len.astype(np.float64)
    scale = float(np.std(difference, ddof=1))
    if scale == 0.0:
        raise ValueError(
            "length difference is constant, so its sample standard deviation is 0 "
            "and the length-controlled win rate is undefined"
        )
    covariate = difference / scale
    win = np.asarray(rates.contribution, dtype=np.float64)
    centered = covariate - float(covariate.mean())
    variance = float(np.dot(centered, centered))
    slope = float(np.dot(centered, win - float(win.mean())) / variance)
    intercept = float(win.mean() - slope * float(covariate.mean()))
    near = float(np.mean(np.abs(difference) < _QUARTER_SD * scale))
    return LengthControlledWinRate(
        intercept=intercept,
        slope=slope,
        fraction_abs_d_below_quarter_sd=near,
    )


def _regularized_incomplete_beta_series(a: float, b: float, x: float) -> float:
    """``I_x(a, b)`` from the hypergeometric series. ``x`` is in ``(0, 1)``."""
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) - math.log(a)
    front = math.exp(log_front)
    total = 1.0
    term = 1.0
    for n in range(500):
        term *= (a + n) * (1.0 - b + n) / ((a + 1.0 + n) * (n + 1)) * x
        total += term
        if abs(term) <= 1e-16 * max(1.0, abs(total)):
            return front * total
    raise ValueError("regularized incomplete beta series did not converge")


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # The series is used on the side that converges. The other side is
    # the complement, and that call does not switch again.
    if x > (a + 1.0) / (a + b + 2.0):
        value = 1.0 - _regularized_incomplete_beta_series(b, a, 1.0 - x)
    else:
        value = _regularized_incomplete_beta_series(a, b, x)
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _student_t_cdf(t: float, df: int) -> float:
    """Student-t CDF. ``df`` is a positive integer.

    For ``t >= 0`` this is ``1 - 0.5 * I_x(df/2, 1/2)`` with
    ``x = df / (df + t^2)``. Negative ``t`` uses symmetry.
    """
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    tail = 0.5 * _regularized_incomplete_beta(0.5 * df, 0.5, x)
    if t > 0.0:
        return 1.0 - tail
    return tail


def _student_t_ppf(probability: float, df: int) -> float:
    """Student-t quantile. Binary search on ``_student_t_cdf``."""
    if not 0.5 < probability < 1.0:
        raise ValueError(f"probability must be in (0.5, 1), got {probability}")
    lo = 0.0
    hi = 1.0
    while _student_t_cdf(hi, df) < probability:
        hi *= 2.0
        if hi > 1e8:
            raise ValueError("student-t quantile did not bracket the probability")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf(mid, df) < probability:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_bootstrap_ci(
    values: ArrayLike,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    alpha: float = 0.05,
) -> PairedBootstrap:
    """Percentile interval for each seed's prompt mean.

    ``values`` has shape ``(n_prompts,)`` or ``(n_seeds, n_prompts)``.
    Each entry is the paired prompt-level number. For a win rate that
    number is the 1 / 0.5 / 0 contribution, so the policy row and the
    baseline row are already one index. One local
    ``numpy.random.Generator`` draws prompt indexes with replacement.
    That same index vector is applied to every seed. This function does
    not call ``numpy.random.seed`` or touch the global generators.

    The point is the mean of the observed prompts, not the mean of the
    bootstrap means. The interval is ``numpy.quantile`` at ``alpha / 2``
    and ``1 - alpha / 2``, linear interpolation, over ``n_resamples``
    resampled means. The default is 10000 resamples.

    ``pooled_mean`` averages the seed-level points with equal weight
    per seed. ``seed_sd`` is the sample standard deviation of those
    points. The three seeds are not resampled as an outer unit: three
    clusters are too few for that bootstrap. The seed standard
    deviation is reported on its own and has no interval from this
    function.
    """
    draws = _positive_int("n_resamples", n_resamples)
    _reject_bool("seed", seed)
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    level = _probability("alpha", alpha)
    if level >= 0.5:
        raise ValueError(f"alpha must be < 0.5, got {alpha!r}")
    _reject_bool("values", values)
    array = np.asarray(values)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    elif array.ndim != 2:
        raise ValueError(
            f"values must have shape (n_prompts,) or (n_seeds, n_prompts), got {array.shape}"
        )
    if array.shape[1] < 1:
        raise ValueError("values must contain at least one prompt")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"values must be numeric, got dtype {array.dtype}")
    observed = array.astype(np.float64, copy=False)
    if not np.isfinite(observed).all():
        raise ValueError("values must be finite")
    n_seeds, n_prompts = observed.shape
    # Local generator. It does not advance the global NumPy RNG.
    generator = np.random.default_rng(seed)
    index = generator.integers(0, n_prompts, size=(draws, n_prompts))
    resampled = observed[:, index]
    means = resampled.mean(axis=2)
    low_q = level / 2.0
    high_q = 1.0 - low_q
    ci_low = np.quantile(means, low_q, axis=1)
    ci_high = np.quantile(means, high_q, axis=1)
    points = observed.mean(axis=1)
    intervals = tuple(
        SeedInterval(value=float(points[i]), ci_low=float(ci_low[i]), ci_high=float(ci_high[i]))
        for i in range(n_seeds)
    )
    pooled = float(points.mean())
    seed_sd = float(np.std(points, ddof=1)) if n_seeds >= 2 else None
    return PairedBootstrap(
        seeds=intervals,
        pooled_mean=pooled,
        seed_sd=seed_sd,
        n_resamples=draws,
        alpha=level,
    )


def tost_equivalence(diffs: ArrayLike, margin: float, *, alpha: float = 0.05) -> TostResult:
    """Closed-form TOST for a mean difference inside ``(-margin, margin)``.

    ``diffs`` is one number per unit, at least two units. The sample
    mean is ``m`` and the sample standard deviation is ``s``, divisor
    ``n - 1``. The standard error is ``s / sqrt(n)``. Degrees of freedom
    are ``n - 1``. The lower one-sided test is ``H0: m <= -margin``
    against ``m > -margin``. The upper test is ``H0: m >= margin``
    against ``m < margin``. ``equivalent`` requires both p-values to be
    strictly below ``alpha``.

    The p-values use the Student-t CDF. For ``t >= 0`` that CDF is
    ``1 - 0.5 * I_x(df/2, 1/2)`` with ``x = df / (df + t^2)``, and
    ``I_x`` is the regularized incomplete beta. The reported interval
    is ``m ± t_{1 - alpha, df} * se``, so ``alpha`` 0.05 is a 90%
    interval. Equivalence is that interval lying inside
    ``(-margin, margin)``.

    When ``s`` is 0 the interval is the point ``m``. The result is
    equivalent when ``abs(m) < margin``, and not equivalent when
    ``abs(m) >= margin``. The function raises when ``margin`` is not
    positive, when ``diffs`` has fewer than two finite numbers, or
    when a value is non-finite. It does not return NaN.
    """
    _reject_bool("margin", margin)
    bound = float(margin)
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError(f"margin must be finite and > 0, got {margin!r}")
    level = _probability("alpha", alpha)
    if level >= 0.5:
        raise ValueError(f"alpha must be < 0.5, got {alpha!r}")
    sample = _as_1d_float("diffs", diffs)
    n = int(sample.shape[0])
    if n < 2:
        raise ValueError(f"tost_equivalence needs at least 2 differences, got {n}")
    mean = float(sample.mean())
    sd = float(np.std(sample, ddof=1))
    df = n - 1
    if sd == 0.0:
        inside = abs(mean) < bound
        # A point on or outside the boundary does not reject the null
        # that sits on that side. A point strictly inside rejects both.
        if mean >= bound:
            p_lower, p_upper = 0.0, 1.0
        elif mean <= -bound:
            p_lower, p_upper = 1.0, 0.0
        else:
            p_lower, p_upper = 0.0, 0.0
        return TostResult(
            mean=mean,
            sd=0.0,
            df=df,
            margin=bound,
            alpha=level,
            p_lower=p_lower,
            p_upper=p_upper,
            ci_low=mean,
            ci_high=mean,
            equivalent=inside,
        )
    se = sd / math.sqrt(n)
    # Survival of the lower null, and CDF of the upper null.
    p_lower = 1.0 - _student_t_cdf((mean + bound) / se, df)
    p_upper = _student_t_cdf((mean - bound) / se, df)
    critical = _student_t_ppf(1.0 - level, df)
    half = critical * se
    return TostResult(
        mean=mean,
        sd=sd,
        df=df,
        margin=bound,
        alpha=level,
        p_lower=p_lower,
        p_upper=p_upper,
        ci_low=mean - half,
        ci_high=mean + half,
        equivalent=p_lower < level and p_upper < level,
    )
