import pandas as pd
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import evaluate, trace
from src.analysis import strat_metrics

def eval_arrival(path):
    rows = []
    for s in config.SEEDS:
        p = f"{path}/runs/ppo_noCB_beta2_delay20000_ppo2_1M_seed{s}.zip"
        S, E, R_slow = evaluate(p, False, 1, 2, delay=178, slow_part=True)
        _, u = trace(p, False, 1, 2, n=5000, delay=178)
        rows.append(dict(strat_metrics(u[-4500:]), seed=s, R=1/S, R_slow=R_slow, energy=E))
    df = pd.DataFrame(rows)

    os.makedirs(f"{path}/results/raw", exist_ok=True)

    df.to_csv(f"{path}/results/raw/results_no_arrival.csv", index=False)
    print(df[["seed", "label", "mean_u", "sat_frac", "R", "energy"]].round(2))

if __name__ == "__main__":
    eval_arrival(config.WORK)