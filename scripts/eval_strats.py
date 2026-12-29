import pandas as pd
import numpy as np
import os
import sys

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import trace, evaluate
from src.analysis import strat_metrics


def eval_strats(p):
    rows = []

    for c in config.DELAY_CONDITIONS:
        for d in config.LOOP_DS:
            for seed in config.SEEDS:

                path = f"{p}/runs/ppo_{c["tag"]}_delay{d}_ppo2_1M_seed{seed}.zip"
                if not os.path.exists(path):
                    continue

                # path, cb, amp, beta, n=2000, delay=0
                _, us = trace(path, c["cb"], c["amp"], c["beta"], n=5000, delay=d)
                u = np.array(us[-4500:], dtype="float32")

                S, E, R_slow, reward, reward_null = evaluate(path, c["cb"], c["amp"], c["beta"], delay=d,
                                                             slow_part=True, with_reward=True)
                rows.append(dict(strat_metrics(u), condition=c["tag"], delay=d, seed=seed, S=S, R=1/S, R_slow=R_slow, energy=E,
                                 reward=reward, reward_null=reward_null, beats_null=reward > reward_null))   
            print(c["tag"], "delay ", d, "done")        


    df = pd.DataFrame(rows)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    df.to_csv(f"{p}/results/raw/results_delay_strategies.csv", index=False)
    print(df[["condition", "delay", "seed", "label", "mean_u", "R", "R_slow", "reward", "reward_null", "beats_null"]].round(2).to_string())
    print(f"saved {len(df)} rows to {p}/results/raw/results_delay_strategies.csv")

if __name__ == "__main__":
    eval_strats(config.WORK)