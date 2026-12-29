"""Checks that the wrappers deliver exactly the stimulation they claim to.

Uses DummyEnv (see conftest.py), so no simulator is needed.
"""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.wrappers import ChargeBalancedWrapper, DelayWrapper


def a(x):
    return np.array([x], dtype=np.float32)


# ---------------------------------------------------------------- DelayWrapper

def test_delay_zero_passes_action_straight_through(dummy):
    env = DelayWrapper(dummy, delay=0)
    env.reset(seed=0)
    _, _, _, _, info = env.step(a(0.7))
    assert dummy.received == pytest.approx([0.7])
    assert info["delivered"] == pytest.approx(0.7)


@pytest.mark.parametrize("d", [1, 5, 16, 178])
def test_delay_impulse_arrives_exactly_d_steps_later(dummy, d):
    """A single pulse at step 0 must reach the neurons at step d, and nothing else."""
    env = DelayWrapper(dummy, delay=d)
    env.reset(seed=0)
    env.step(a(1.0))
    for _ in range(d + 5):
        env.step(a(0.0))
    expected = np.zeros(d + 6)
    expected[d] = 1.0
    assert np.allclose(dummy.received, expected)


def test_delay_info_reports_what_was_delivered(dummy):
    env = DelayWrapper(dummy, delay=3)
    env.reset(seed=0)
    delivered = [env.step(a(v))[4]["delivered"] for v in [0.1, 0.2, 0.3, 0.4, 0.5]]
    assert delivered == pytest.approx([0.0, 0.0, 0.0, 0.1, 0.2])
    assert isinstance(delivered[0], float)


def test_delay_buffer_is_emptied_by_reset(dummy):
    """Actions queued in one episode must not leak into the next."""
    env = DelayWrapper(dummy, delay=4)
    env.reset(seed=0)
    for _ in range(10):
        env.step(a(1.0))
    env.reset(seed=0)
    for _ in range(4):
        env.step(a(0.0))
    assert dummy.received == pytest.approx([0.0] * 4)


def test_delay_does_not_alias_the_action_array(dummy):
    """Changing the array after stepping must not change what is in the queue."""
    env = DelayWrapper(dummy, delay=2)
    env.reset(seed=0)
    act = a(0.5)
    env.step(act)
    act[0] = -0.9
    env.step(a(0.0))
    env.step(a(0.0))
    assert dummy.received[2] == pytest.approx(0.5)


def test_delay_leaves_observation_unchanged(dummy):
    env = DelayWrapper(dummy, delay=8)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (250,)
    obs, *_ = env.step(a(0.3))
    assert obs.shape == (250,)


# ------------------------------------------------------- ChargeBalancedWrapper

def test_cb_observation_has_previous_action_appended(dummy):
    env = ChargeBalancedWrapper(dummy, amplitude=1.0, beta=2.0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (251,) and obs.dtype == np.float32
    assert obs[-1] == 0.0
    obs, *_ = env.step(a(0.6))
    assert obs[-1] == pytest.approx(0.6)


def test_cb_constant_command_delivers_zero_net_current(dummy):
    """Holding 0.5 gives one half-step of 0.25, then nothing: no DC is possible."""
    env = ChargeBalancedWrapper(dummy, amplitude=1.0, beta=2.0)
    env.reset(seed=0)
    for _ in range(4):
        env.step(a(0.5))
    assert dummy.received == pytest.approx([0.25, 0.0, 0.0, 0.0])


def test_cb_alternating_command_is_charge_balanced(dummy):
    """Any command sequence that returns to its start delivers zero total charge."""
    env = ChargeBalancedWrapper(dummy, amplitude=1.0, beta=2.0)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for v in rng.uniform(-1, 1, 200):
        env.step(a(v))
    env.step(a(0.0))                     # return to the starting command
    assert sum(dummy.received) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("amp", [1.0, 3.0])
def test_cb_amplitude_scales_the_applied_current(dummy, amp):
    env = ChargeBalancedWrapper(dummy, amplitude=amp, beta=2.0)
    env.reset(seed=0)
    _, _, _, _, info = env.step(a(1.0))
    assert dummy.received[0] == pytest.approx(amp / 2)
    assert info["applied"] == pytest.approx(amp / 2)
    assert abs(env.step(a(-1.0))[4]["applied"]) == pytest.approx(amp)   # full swing


@pytest.mark.parametrize("beta", [2.0, 0.01])
def test_cb_reward_uses_beta_energy_penalty(dummy, beta):
    """DummyEnv charges -2|applied|; after the wrapper it must be -beta|applied|."""
    env = ChargeBalancedWrapper(dummy, amplitude=1.0, beta=beta)
    env.reset(seed=0)
    for cmd in [1.0, -1.0, 0.3]:
        _, reward, _, _, info = env.step(a(cmd))
        assert reward == pytest.approx(-beta * abs(info["applied"]))


@pytest.mark.filterwarnings("ignore:.*different from the unwrapped version")
def test_cb_passes_gymnasium_env_checker(dummy):
    check_env(ChargeBalancedWrapper(dummy, amplitude=1.0, beta=2.0), skip_render_check=True)


# ---------------------------------------------------------- both, as stacked

def test_cb_outside_delay_delays_the_biphasic_current(dummy):
    """make_env puts DelayWrapper innermost: the CB current arrives d steps late."""
    d = 5
    env = ChargeBalancedWrapper(DelayWrapper(dummy, delay=d), amplitude=1.0, beta=2.0)
    env.reset(seed=0)
    env.step(a(1.0))          # applied +0.5
    env.step(a(0.0))          # applied -0.5
    for _ in range(d + 2):
        env.step(a(0.0))
    expected = np.zeros(d + 4)
    expected[d], expected[d + 1] = 0.5, -0.5
    assert np.allclose(dummy.received, expected)


@pytest.mark.parametrize("beta", [2.0, 0.01])
def test_cb_with_delay_charges_beta_for_the_delivered_current(dummy, beta):
    env = ChargeBalancedWrapper(DelayWrapper(dummy, delay=4), amplitude=3.0, beta=beta)
    env.reset(seed=0)
    for cmd in [1.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0]:
        _, reward, _, _, info = env.step(a(cmd))
        assert reward == pytest.approx(-beta * abs(info["delivered"]), abs=1e-6)