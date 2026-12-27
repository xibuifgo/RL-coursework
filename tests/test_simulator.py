"""End-to-end checks on the real oscillator simulator.

Skipped automatically where oscillator_cpp is not built (e.g. Windows); run them in
Colab after scripts/setup_colab.sh. They take about 20 seconds in total.
"""
import numpy as np
import pytest

from conftest import simulator_available

pytestmark = pytest.mark.skipif(not simulator_available(),
                                reason="oscillator_cpp not built (run scripts/setup_colab.sh)")


@pytest.fixture
def env():
    from src.osc_env_gymnasium import oscillatorEnv
    return oscillatorEnv()


def zero():
    return np.array([0.0], dtype=np.float32)


def test_reset_returns_obs_and_info(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (250,) and obs.dtype == np.float32
    assert isinstance(info, dict)


def test_step_returns_gymnasium_five_tuple(env):
    env.reset(seed=0)
    out = env.step(zero())
    assert len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert obs.shape == (250,)
    assert isinstance(reward, float)
    assert terminated is False
    assert "x" in info


def test_passes_gymnasium_env_checker(env):
    from gymnasium.utils.env_checker import check_env
    check_env(env, skip_render_check=True)


def test_uncontrolled_oscillation_matches_measured_baseline(env):
    """std(X) with no stimulation was measured at about 1.0-1.08."""
    env.reset(seed=0)
    xs = [env.step(zero())[4]["x"] for _ in range(4000)][2000:]
    assert 0.9 < np.std(xs) < 1.2


def test_simulator_is_deterministic(env):
    """The C code ignores the Python seed: two runs give identical traces."""
    runs = []
    for _ in range(2):
        env.reset(seed=0)
        runs.append([env.step(zero())[4]["x"] for _ in range(500)])
    assert np.allclose(runs[0], runs[1])


def test_episode_truncates_at_ep_length(env):
    env.reset(seed=0)
    truncated = False
    for i in range(env.ep_length):
        _, _, _, truncated, _ = env.step(zero())
    assert truncated


def test_constant_controller_reproduces_saved_results():
    """Spot values from results_constant_sweep.csv: null R ~ 0.99, +1 quenches, +0.06 amplifies."""
    from src import evaluate
    if not hasattr(evaluate, "evaluate_const"):
        pytest.skip("evaluate_const not in src/evaluate.py yet")
    R = {c: 1 / evaluate.evaluate_const(c, False, 1, 2, delay=0)[0] for c in [0.0, 1.0, 0.06]}
    assert R[0.0] == pytest.approx(0.99, abs=0.02)
    assert R[1.0] < 0.01
    assert R[0.06] == pytest.approx(1.23, abs=0.02)


def test_constant_controller_is_unaffected_by_delay():
    from src import evaluate
    if not hasattr(evaluate, "evaluate_const"):
        pytest.skip("evaluate_const not in src/evaluate.py yet")
    r0 = 1 / evaluate.evaluate_const(0.06, False, 1, 2, delay=0)[0]
    r178 = 1 / evaluate.evaluate_const(0.06, False, 1, 2, delay=178)[0]
    assert r0 == pytest.approx(r178, abs=0.01)
