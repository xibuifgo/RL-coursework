"""Numerical stability of the simulator under charge-balanced stimulation.

Used to choose the largest safe amplitude for the CB conditions (amp 3 was chosen).
Test 1: random commands for 3000 steps at each amplitude.
Test 2: worst case, the command flips between +1 and -1 every `period` steps,
        at amp 3, 4 and 5. A run counts as unstable if X becomes non-finite or |X| > 1000.
  -> results/raw/results_amplitude_check.csv

Usage (Colab, after scripts/setup_colab.sh):
    WORK=/content/drive/MyDrive/rl_dbs python scripts/check_amplitude.py
Runtime: about 1 minute.
"""
import os
import sys

import numpy as np
import pandas as pd

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config  # noqa: F401  (puts the simulator on the path)
from src.osc_env_gymnasium import oscillatorEnv
from src.wrappers import ChargeBalancedWrapper

N_STEPS = 3000
LIMIT = 1e3
RANDOM_AMPS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
FLIP_AMPS = [3.0, 4.0, 5.0]
FLIP_PERIODS = [1, 2, 5, 10, 20, 40, 80, 160]


def run(amp, command):
    """Step a CB environment with command(i); return (stable, max|X|)."""
    env = ChargeBalancedWrapper(oscillatorEnv(), amplitude=amp)
    env.reset(seed=0)
    maxx = 0.0
    with np.errstate(all="ignore"):              # overflow is what we are testing for
        for i in range(N_STEPS):
            x = env.step(np.array([command(i)], dtype=np.float32))[4]["x"]
            if not np.isfinite(x) or abs(x) > LIMIT:
                return False, float("inf")
            maxx = max(maxx, abs(x))
    return True, maxx


def check_amplitude(p):
    rows = []
    rng = np.random.default_rng(0)
    for amp in RANDOM_AMPS:
        cmds = rng.uniform(-1, 1, N_STEPS)
        ok, maxx = run(amp, lambda i: cmds[i])
        rows.append(dict(test="random", amp=amp, flip_period=None, stable=ok, max_abs_X=maxx))
        print(f"random      amp {amp}: stable {ok}  max|X| {maxx:.2f}")
    for amp in FLIP_AMPS:
        for period in FLIP_PERIODS:
            ok, maxx = run(amp, lambda i: 1.0 if (i // period) % 2 == 0 else -1.0)
            rows.append(dict(test="flip", amp=amp, flip_period=period, stable=ok, max_abs_X=maxx))
            print(f"flip {period:>3}    amp {amp}: stable {ok}  max|X| {maxx:.2f}")

    df = pd.DataFrame(rows)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    out = f"{p}/results/raw/results_amplitude_check.csv"
    df.to_csv(out, index=False)
    print(f"saved {len(df)} rows to {out}")


if __name__ == "__main__":
    check_amplitude(config.WORK)