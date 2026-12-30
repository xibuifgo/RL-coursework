import os
import sys

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.analysis import strat_metrics
from src.evaluate import make_env


def record_actions(path, c, delay):
    """The agent's own actions over the last 4500 of 5000 steps (same protocol as evaluate)."""
    model = PPO.load(path)
    env = make_env(c["cb"], c["amp"], c["beta"], delay)
    obs, info = env.reset(seed=0)
    zero = np.array([0.0], dtype=np.float32)
    for _ in range(4000):
        obs, _, _, _, info = env.step(zero)
    actions = []
    for _ in range(5000):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(action)
        actions.append(float(action[0]))
    return np.array(actions[500:])


def eval_cb_actions(p):
    # agents trained without delay (4 conditions), then those trained with it
    runs = [(c, 0) for c in config.CONDITIONS if c["cb"]]
    runs += [(c, d) for c in config.DELAY_CONDITIONS if c["cb"] for d in config.LOOP_DS]

    rows = []
    for c, d in runs:
        for seed in config.SEEDS:
            name = config.model_name(f"{c['tag']}_delay{d}" if d else c["tag"], seed)
            path = f"{p}/runs/{name}.zip"
            if not os.path.exists(path):
                continue
            m = strat_metrics(record_actions(path, c, d))
            rows.append(dict(condition=c["tag"], delay=d, seed=seed, label=m["label"],
                             mean_action=m["mean_u"], std_action=m["std_u"], sat_frac=m["sat_frac"]))

    df = pd.DataFrame(rows)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    out = f"{p}/results/raw/results_cb_actions.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string())
    print(f"saved {len(df)} rows to {out}")


if __name__ == "__main__":
    eval_cb_actions(config.WORK)