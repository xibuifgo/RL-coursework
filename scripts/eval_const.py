import pandas as pd
import numpy as np
import os
import sys

# Telling python where the oscillator_cpp code is 
sys.path.insert(0, os.environ.get("RLDBS_DIR", "/content/RL-DBS"))

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.evaluate import evaluate_const
from src import config

def const_sweep(path):

    results = []

    for c in np.round(np.linspace(-1, 1, 201), 2):
        S, mean = evaluate_const(c, False, 1, 2, delay=0)
        results.append(dict(constant=c, S=S, R=1/S, energy=mean))

    df = pd.DataFrame(results)
    os.makedirs(f"{path}/results/raw", exist_ok=True)
    df.to_csv(f"{path}/results/raw/results_dc_input_FULL_SWEEP.csv", index=False)

def d_check(path):

    # Testing to see if it changes with delay
    with_d = []

    for c in [1, 0.53, -0.45, 0.06, 0]:
        S, mean = evaluate_const(c, False, 1, 2, delay=178)
        with_d.append(dict(constant=c, S=S, R=1/S, energy=mean))

    df = pd.DataFrame(with_d)
    os.makedirs(f"{path}/results/raw", exist_ok=True)
    df.to_csv(f"{path}/results/raw/results_dc_input_WITH_delay.csv", index=False)


if __name__ == "__main__":
    const_sweep(config.WORK)
    d_check(config.WORK)