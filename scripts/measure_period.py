import os
import sys

import numpy as np
import pandas as pd

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import make_env

N_WARMUP = 2000
N_MEASURE = 5000


def measure_period(p):
    env = make_env(False)
    env.reset(seed=0)
    zero = np.array([0.0], dtype=np.float32)

    for _ in range(N_WARMUP):
        env.step(zero)
    x = np.array([env.step(zero)[4]["x"] for _ in range(N_MEASURE)])

    above = x > x.mean()
    crossings = np.where(~above[:-1] & above[1:])[0]     # steps where X rises through its mean
    periods = np.diff(crossings)

    df = pd.DataFrame([dict(T_mean_steps=periods.mean(), T_std_steps=periods.std(), n_cycles=len(periods),
                            std_X=x.std(), mean_X=x.mean(), n_warmup=N_WARMUP, n_measure=N_MEASURE)])
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    df.to_csv(f"{p}/results/raw/results_period.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    measure_period(config.WORK)