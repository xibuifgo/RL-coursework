"""The confound check: unconstrained PPO with Stable-Baselines3's DEFAULT settings.

With SB3 defaults (n_steps 2048, batch 64, 10 epochs, lr 3e-4, no entropy bonus),
PPO converges to a constant DC offset that silences the population. This is why the
main experiments use the PPO2 settings of the original paper (config.PPO2_LIKE).

Trains one agent (seed 0, 1M steps) if it does not exist yet, then evaluates it with
the standard protocol (src/evaluate.py).
  -> runs/ppo_noCB_sb3default_1M_seed0.zip
  -> results/raw/results_sb3_defaults.csv

To reuse the agent trained earlier, copy it to runs/ppo_noCB_sb3default_1M_seed0.zip
first; the script then only evaluates it.

Usage (Colab, after scripts/setup_colab.sh):
    WORK=/content/drive/MyDrive/rl_dbs python scripts/run_sb3_defaults.py
Runtime: about 20-30 minutes if it trains, a few seconds if the model exists.
"""
import json
import os
import sys
import time

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import evaluate, make_env

NAME = "ppo_noCB_sb3default_1M_seed0"
SEED = 0


def run_sb3_defaults(p):
    os.makedirs(f"{p}/runs", exist_ok=True)
    model_path = f"{p}/runs/{NAME}.zip"

    if os.path.exists(model_path):
        print("skip training (already done):", NAME)
    else:
        env = Monitor(make_env(False), filename=f"{p}/runs/{NAME}_monitor")
        model = PPO("MlpPolicy", env, seed=SEED, verbose=0,
                    policy_kwargs=dict(net_arch=config.NET_ARCH))      # SB3 default hyperparameters
        t0 = time.time()
        model.learn(total_timesteps=config.TOTAL_TIMESTEPS)
        model.save(model_path)
        with open(f"{p}/runs/{NAME}_config.json", "w") as f:
            json.dump({"condition": "noCB_beta2", "hyperparameters": "stable-baselines3 defaults",
                       "seed": SEED, "net_arch": config.NET_ARCH,
                       "total_timesteps": config.TOTAL_TIMESTEPS,
                       "training_time_s": time.time() - t0}, f, indent=2)
        print("saved:", NAME)

    S, E, R_slow = evaluate(model_path, False, 1.0, 2.0, slow_part=True)
    df = pd.DataFrame([dict(condition="noCB_beta2", params="sb3_defaults", seed=SEED,
                            S=S, R=1 / S, R_slow=R_slow, energy=E)])
    os.makedirs(f"{p}/results/raw", exist_ok=True)
    out = f"{p}/results/raw/results_sb3_defaults.csv"
    df.to_csv(out, index=False)
    print(f"SB3 defaults: S = {S:.2f}, R = {1 / S:.3f}, energy = {E:.3f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    run_sb3_defaults(config.WORK)