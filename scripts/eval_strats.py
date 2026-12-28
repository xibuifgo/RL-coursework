import pandas as pd
import numpy as np
import os

from src import config
from src.evaluate import trace, evaluate
from src.analysis import strat_metrics


def eval_strats(p):
    labels = []

    for d in config.LOOP_DS:
        for seed in config.SEEDS:

            path = f"{p}/runs/ppo_noCB_beta2_delay{d}_ppo2_1M_seed{seed}"

            # path, cb, amp, beta, n=2000, delay=0
            _, us = trace(path, False, 1, 2, n=5000, delay=d)
            u = np.array(us[-4500:], dtype="float32")

            S, E, R_slow = evaluate(path, False, 1, 2, delay=d, slow_part=True) 
            labels.append(dict(strat_metrics(u), delay=d, seed=seed, S=S, R=1/S, R_slow=R_slow, energy=E))           


    df_label = pd.DataFrame(labels)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    df_label.to_csv(f"{p}/results/raw/results_delay_strategies.csv", index=False)

if __name__ == "__main__":
    eval_strats(config.WORK)