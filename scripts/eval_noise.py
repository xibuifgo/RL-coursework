import os
import sys

import pandas as pd
from stable_baselines3 import PPO

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import evaluate


def eval_noise(p):
    rows = []

    for c in config.DELAY_CONDITIONS:
        for d in [0] + config.LOOP_DS:
            for seed in config.SEEDS:

                if d == 0:
                    path = config.model_path(p, c["tag"], seed)
                else:
                    path = f"{p}/runs/ppo_{c['tag']}_delay{d}_ppo2_1M_seed{seed}.zip"

                if not os.path.exists(path):
                    print("missing, skipped:", path)
                    continue

                S, E, reward, reward_null = evaluate(path, c["cb"], c["amp"], c["beta"], delay=d, with_reward=True)
                noise_std = float(PPO.load(path).policy.log_std.exp().item())
                rows.append(dict(condition=c["tag"], delay=d, seed=seed, noise_std=noise_std,
                                 R=1/S, energy=E, reward=reward, reward_null=reward_null))

    df = pd.DataFrame(rows)
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    df.to_csv(f"{p}/results/raw/results_noise_reward.csv", index=False)
    print(df.round(2).to_string())
    print(f"saved {len(df)} rows to {p}/results/raw/results_noise_reward.csv")


if __name__ == "__main__":
    eval_noise(config.WORK)