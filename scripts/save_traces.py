import os
import sys

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import evaluate, make_env

N_WARMUP = 4000      # no stimulation, discarded
N_STEPS = 2000       # agent switched on

AGENTS = [  # name in the figure, model file, cb, amp, beta, delay used in training and here
    ("No delay, seed 0",       "ppo_CB_amp3_beta0.01_ppo2_1M_seed0",         True, 3.0, 0.01, 0),
    ("Trained with \u03c4 = 16, seed 2", "ppo_CB_amp3_beta0.01_delay16_ppo2_1M_seed2", True, 3.0, 0.01, 16),
    ("Trained with \u03c4 = 32, seed 0", "ppo_CB_amp3_beta0.01_delay32_ppo2_1M_seed0", True, 3.0, 0.01, 32),
]


def record(model_path, cb, amp, beta, delay):
    """Run one agent; return the delivered current u and the mean field X, per agent step."""
    model = PPO.load(model_path)
    env = make_env(cb, amp, beta, delay)
    obs, info = env.reset(seed=0)
    zero = np.array([0.0], dtype=np.float32)
    for _ in range(N_WARMUP):
        obs, _, _, _, info = env.step(zero)

    us, xs = [], []
    for _ in range(N_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(action)
        # "delivered" = what reached the neurons (after the delay); falls back to the
        # charge-balanced current, or the raw action, when there is no delay wrapper
        u = info.get("delivered", info.get("applied", float(action[0])))
        us.append(float(u))
        xs.append(float(info["x"]))
    return us, xs


def save_traces(p):
    rows = []
    for name, model, cb, amp, beta, d in AGENTS:
        path = f"{p}/runs/{model}.zip"
        S, _, R_slow = evaluate(path, cb, amp, beta, delay=d, slow_part=True)   # standard protocol
        us, xs = record(path, cb, amp, beta, d)
        for step, (u, x) in enumerate(zip(us, xs)):
            rows.append(dict(agent=name, R=1 / S, R_slow=R_slow, step=step, u=u, x=x))
        print(f"{name}: R = {1 / S:.2f}, R_slow = {R_slow:.2f}, max |u| = {max(abs(v) for v in us):.2f}")

    df = pd.DataFrame(rows)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    out = f"{p}/results/raw/results_traces.csv"
    df.to_csv(out, index=False)
    print(f"saved {len(df)} rows to {out}")


if __name__ == "__main__":
    save_traces(config.WORK)