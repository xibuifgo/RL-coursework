"""Shared test setup.

Puts the repo root on the path (so `from src import ...` works from anywhere) and
provides DummyEnv, a tiny stand-in for the oscillator environment. The wrapper and
analysis tests use it, so they run anywhere, including Windows, without the simulator.
"""
import os
import sys

import numpy as np
import gymnasium as gym
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import config  # noqa: E402,F401  (also puts RLDBS_DIR on the path)


class DummyEnv(gym.Env):
    """Same spaces and reward form as oscillatorEnv, but no neurons.

    It records every action it receives in `self.received`, so tests can check
    exactly what a wrapper passed down. Reward = -2|action|, like the energy term
    of the real reward, so the beta correction can be checked exactly.
    """
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(-1.5, 1.5, shape=(250,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.received = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.received = []
        return np.zeros(250, dtype=np.float32), {}

    def step(self, action):
        a = float(np.asarray(action).reshape(-1)[0])
        self.received.append(a)
        reward = -2.0 * abs(a)
        return np.zeros(250, dtype=np.float32), reward, False, False, {}


@pytest.fixture
def dummy():
    return DummyEnv()


def simulator_available():
    try:
        import oscillator_cpp  # noqa: F401
        return True
    except ImportError:
        return False
