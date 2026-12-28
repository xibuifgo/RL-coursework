import os
import sys

import pandas as pd

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import evaluate


def eval_grid(path):
    rows = []
    for c in config.CONDITIONS:
        for seed in config.SEEDS:
            name = config.model_name(c["tag"], seed)
            S, E, R_slow = evaluate(config.model_path(path, c["tag"], seed), c["cb"], c["amp"], c["beta"], slow_part=True)
            rows.append(dict(condition=c["tag"], seed=seed, S=S, R=1/S, R_slow=R_slow, energy=E,
                             stimulates=E > 0.001, suppresses=(E > 0.001) and (S > 1.1), model=name))
            print(f"{c['tag']:<18} seed {seed}  S={S:.2f}  R={1/S:.3f}  energy={E:.4f}")

    os.makedirs(f"{path}/results/raw", exist_ok=True)
    df = pd.DataFrame(rows)
    out = f"{path}/results/raw/results_grid_eval.csv"
    df.to_csv(out, index=False)
    print(df.groupby("condition").agg(R_mean=("R", "mean"), energy_mean=("energy", "mean"),
                                      n_stimulate=("stimulates", "sum"),
                                      n_suppress=("suppresses", "sum")))
    print(f"saved {len(df)} rows to {out}")


if __name__ == "__main__":
    eval_grid(config.WORK)