import os
import sys

import numpy as np
import pandas as pd

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config  # noqa: F401  (puts the simulator on the path)
from src.osc_env_gymnasium import oscillatorEnv

N_WARMUP = 2000     # discarded, as in the evaluation protocol
N_MEASURE = 5000


def measure_period(p):
    env = oscillatorEnv()
    env.reset(seed=0)
    zero = np.array([0.0], dtype=np.float32)

    for _ in range(N_WARMUP):
        env.step(zero)
    xs = np.array([env.step(zero)[4]["x"] for _ in range(N_MEASURE)])

    m = xs.mean()
    ups = np.where((xs[:-1] < m) & (xs[1:] >= m))[0]     # upward mean-crossings
    gaps = np.diff(ups)

    row = dict(T_mean_steps=gaps.mean(), T_std_steps=gaps.std(), n_cycles=len(gaps),
               std_X=xs.std(), mean_X=m, n_warmup=N_WARMUP, n_measure=N_MEASURE)
    df = pd.DataFrame([row])
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    out = f"{p}/results/raw/results_period.csv"
    df.to_csv(out, index=False)
    print(f"T = {gaps.mean():.1f} +/- {gaps.std():.1f} steps over {len(gaps)} cycles; "
          f"std(X) = {xs.std():.3f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    measure_period(config.WORK)