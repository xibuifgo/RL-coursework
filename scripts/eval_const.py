import pandas as pd
import numpy as np
import os
import sys

# Telling python where the oscillator_cpp code is 
sys.path.insert(0, os.environ.get("RLDBS_DIR", "/content/RL-DBS"))

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.evaluate import evaluate_const, make_env
from src.analysis import slow
from src import config


def alternating_check(p, amp=3.0, beta=0.01, delays=(0, 16, 32)):

    rows = []

    for d in delays:
        env = make_env(True, amp, beta, delay=d)
        _, info = env.reset(seed=0)
        z = np.array([0.0], dtype="float32")

        for i in range(2000):
            env.step(z)

        before = [env.step(z)[4]["x"] for i in range(2000)]

        after, energy = [], []

        for j in range(5000):

            a = np.array([1.0 if j % 2 == 0 else -1.0], dtype="float32")
            _, _, _, _, info = env.step(a)
            after.append(info["x"])
            energy.append(abs(info["applied"]))

        S = np.std(before) / np.std(after[500:])
        R_slow = np.std(slow(after[500:])) / np.std(slow(before))

        rows.append(dict(controller="alternating ±1", amp=amp, beta=beta, delay=d,
                         S=S, R=1/S, R_slow=R_slow, energy=np.mean(energy[500:])))

        print(f"alt. controller ±1, delay {d:>2}: R = {1/S:.2f} R_slow = {R_slow:.2f}  energy = {np.mean(energy[500:]):.2f}")

    os.makedirs(f"{p}/results/raw", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{p}/results/raw/results_alt_check.csv", index=False)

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
    alternating_check(config.WORK)