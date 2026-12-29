import os
import sys

import pandas as pd

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import evaluate


def eval_testtime_delay(p):
    """Agents trained without delay, evaluated at every test-time delay."""
    rows = []
    for c in config.CONDITIONS:
        for seed in config.SEEDS:
            model = config.model_path(p, c["tag"], seed)
            for d in config.DELAYS:
                S, E, R_slow = evaluate(model, c["cb"], c["amp"], c["beta"], delay=d, slow_part=True)
                rows.append(dict(condition=c["tag"], seed=seed, delay=d,
                                 tau_over_T=d / config.T_NATURAL,
                                 S=S, R=1 / S, R_slow=R_slow, energy=E))
            print(c["tag"], "seed", seed, "done")

    df = pd.DataFrame(rows)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    out = f"{p}/results/raw/results_delay_testtime.csv"
    df.to_csv(out, index=False)
    print(df.pivot_table(index=["condition", "seed"], columns="delay", values="R").round(2))
    print(f"saved {len(df)} rows to {out}")


def eval_trained_delay(p):
    """At each training delay: delay-trained agents vs delay-free agents of the same condition."""
    rows = []
    for c in config.DELAY_CONDITIONS:
        for d in config.LOOP_DS:
            for seed in config.SEEDS:
                trained = f"{p}/runs/ppo_{c['tag']}_delay{d}_ppo2_1M_seed{seed}.zip"
                if not os.path.exists(trained):
                    continue
                free = config.model_path(p, c["tag"], seed)
                for label, model in [("with delay", trained), ("without delay", free)]:
                    S, E, R_slow = evaluate(model, c["cb"], c["amp"], c["beta"], delay=d, slow_part=True)
                    rows.append(dict(condition=c["tag"], train=label, delay=d,
                                     tau_over_T=d / config.T_NATURAL, seed=seed,
                                     S=S, R=1 / S, R_slow=R_slow, energy=E))

    df = pd.DataFrame(rows)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    out = f"{p}/results/raw/results_delay_trained.csv"
    df.to_csv(out, index=False)
    print(df.pivot_table(index=["condition", "delay", "seed"], columns="train", 
                         values=["R", "R_slow"]).round(2))
    print(f"saved {len(df)} rows to {out}")


if __name__ == "__main__":
    eval_testtime_delay(config.WORK)
    eval_trained_delay(config.WORK)
