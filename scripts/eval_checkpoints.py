import pandas as pd
import os
import sys

# Telling python where the oscillator_cpp code is 
sys.path.insert(0, os.environ.get("RLDBS_DIR", "/content/RL-DBS"))

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import evaluate


def eval_ckpt(p):

    # ckpt_ppo_noCB_beta2_delay16_ppo2_1M_seed0
    values = []

    for d in config.LOOP_DS:
        for seed in config.SEEDS:
            for steps in [200_000, 400_000, 600_000, 800_000, 1_000_000]:
                name = f"ppo_noCB_beta2_delay{d}_ppo2_1M_seed{seed}"
                path = f"{p}/runs/ckpt_{name}/{name}_{steps}_steps.zip"
                S, E, R_slow = evaluate(path, False, 1, 2, delay=d, slow_part=True)
                values.append(dict(delay=d, seed=seed, steps=steps, S=S, R=1/S, R_slow=R_slow, energy=E))

    val_df = pd.DataFrame(values)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    val_df.to_csv(f"{p}/results/raw/results_checkpoints.csv", index=False)

def eval_ckpt_no_d(p):

    # ckpt_ppo_noCB_beta2_delay16_ppo2_1M_seed0
    values_no_d = []

    for seed in range(3):
        for steps in [200_000, 400_000, 600_000, 800_000, 1_000_000]:
            name = f"ppo_noCB_beta2_ppo2_1M_seed{seed}"
            path = f"{p}/runs/ckpt_{name}/{name}_{steps}_steps.zip"
            S, E, R_slow = evaluate(path, False, 1, 2, delay=0, slow_part=True)
            values_no_d.append(dict(delay=0, seed=seed, steps=steps, S=S, R=1/S, R_slow=R_slow, energy=E))

    val_no_d_df = pd.DataFrame(values_no_d)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    val_no_d_df.to_csv(f"{p}/results/raw/results_checkpoints_no_delay.csv", index=False)

if __name__ == "__main__":
    eval_ckpt(config.WORK)
    eval_ckpt_no_d(config.WORK)