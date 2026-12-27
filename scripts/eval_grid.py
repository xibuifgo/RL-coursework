import pandas as pd
import os
import sys

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import evaluate

def eval_grid(path):

    rows = []
    for c in config.CONDITIONS:
        for seed in config.SEEDS:
            name = config.model_name(c["tag"], seed=seed, S=S, energy=E)
            S, E = evaluate(config.model_path(path, c["tag"], seed), c["cb"], c["amp"], c["beta"])
            rows.append(dict(condition=c["tag"], seed=seed, S=S, R=1/S, energy=E,
                            stimulates=E > 0.001, suppresses=(E > 0.001) and (S > 1.1), model=name))
            print(f"{c['tag']:<18} seed {seed}  S={S:.2f}  energy={E:.4f}")

    os.makedirs(f"{path}/results/raw", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{path}/results/raw/results_grid_eval.csv", index=False)
    print(df.groupby("condition").agg(S_mean=("S", "mean"), S_std=("S", "std"),
                                    energy_mean=("energy", "mean"),
                                    n_stimulate=("stimulates", "sum"),
                                    n_suppress=("suppresses", "sum")))

if __name__ == "__main__":
    eval_grid(config.WORK)