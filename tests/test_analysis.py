"""Checks strat_metrics on synthetic action traces with known answers."""
import numpy as np
import pytest

from src import config
from src.analysis import strat_metrics

N = 4500
T = config.T_NATURAL
from src.analysis import slow


def test_slow_removes_step_by_step_flipping():
    """A forced response flipping every step has no slow part."""
    x = np.tile([1.5, -1.5], 2500)
    assert np.std(slow(x)) == pytest.approx(0.0, abs=1e-9)


def test_slow_keeps_the_natural_rhythm():
    """A sine at the natural period keeps (almost) all of its size."""
    t = np.arange(5000)
    x = np.sin(2 * np.pi * t / config.T_NATURAL)
    assert np.std(slow(x)) == pytest.approx(np.std(x), rel=0.02)


def test_slow_separates_a_mix():
    """Natural rhythm + forced flipping: only the rhythm survives."""
    t = np.arange(5000)
    rhythm = np.sin(2 * np.pi * t / config.T_NATURAL)
    x = rhythm + np.tile([1.5, -1.5], 2500)
    assert np.std(slow(x)) == pytest.approx(np.std(rhythm), rel=0.03)


def square_wave(period_steps, n=N):
    t = np.arange(n)
    return np.where(np.sin(2 * np.pi * (t + 0.5) / period_steps) >= 0, 1.0, -1.0)


@pytest.mark.parametrize("c", [0.53, -0.45, 1.0, -1.0])
def test_constant_is_dc(c):
    m = strat_metrics(np.full(N, c))
    assert m["label"] == "DC"
    assert m["mean_u"] == pytest.approx(c)
    assert m["mean_abs_u"] == pytest.approx(abs(c))
    assert m["std_u"] == pytest.approx(0.0, abs=1e-9)
    assert m["crossings"] == 0
    assert np.isnan(m["period_T"])


def test_saturated_constant_has_full_saturation_fraction():
    assert strat_metrics(np.full(N, 1.0))["sat_frac"] == pytest.approx(1.0)
    assert strat_metrics(np.full(N, 0.53))["sat_frac"] == pytest.approx(0.0)


@pytest.mark.parametrize("periods_in_T", [1.0, 2.78])
def test_square_wave_is_time_varying_with_correct_period(periods_in_T):
    m = strat_metrics(square_wave(periods_in_T * T))
    assert m["label"] == "Time-varying"
    assert m["mean_u"] == pytest.approx(0.0, abs=0.05)
    assert m["ratio"] == pytest.approx(1.0, abs=0.01)
    assert m["sat_frac"] == pytest.approx(1.0)
    # Counting whole crossings limits the resolution: at about 2.8 T there are only
    # ~20 crossings in 4500 steps, so one crossing more or less is a ~5% change
    # (20 crossings -> 2.78 T, 19 -> 2.92 T). Allow one crossing of error.
    one_crossing = 1 / max(m["crossings"] - 1, 1)
    assert m["period_T"] == pytest.approx(periods_in_T, rel=one_crossing + 0.01)


def test_all_zeros_is_inactive_and_does_not_crash():
    """mean|u| = 0 must not divide by zero; the ratio is NaN, not an error."""
    m = strat_metrics(np.zeros(N))
    assert m["label"] == "Inactive"
    assert np.isnan(m["ratio"])


def test_tiny_output_is_inactive():
    assert strat_metrics(np.full(N, 0.0005))["label"] == "Inactive"


def test_weak_offset_below_dc_floor_is_not_dc():
    """mean|u| must exceed 0.05 to count as DC."""
    assert strat_metrics(np.full(N, 0.03))["label"] != "DC"


def test_drifting_offset_near_threshold():
    """A slowly drifting negative offset like agent tau16 s0: mean -0.45, ratio ~0.3.
    The pre-set rule calls it Time-varying (ratio above 0.2); this documents that."""
    u = np.linspace(-0.2, -0.7, N)
    m = strat_metrics(u)
    assert m["ratio"] > 0.2
    assert m["label"] == "Time-varying"


def test_returns_all_expected_keys():
    keys = {"mean_abs_u", "mean_u", "std_u", "ratio", "sat_frac",
            "crossings", "period_T", "label"}
    assert keys <= set(strat_metrics(np.full(N, 0.5)))


def test_period_uses_trace_length_not_a_fixed_4500():
    """Same square wave, shorter window: the period must not change."""
    u = square_wave(T)
    assert strat_metrics(u[:2000])["period_T"] == pytest.approx(1.0, rel=0.05)
