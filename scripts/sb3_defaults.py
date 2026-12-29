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
                    policy_kwargs=dict(net_arch=config.NET_ARCH))      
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


def sb3_defaults_delay(p):
    """The SB3-defaults agent (a learned constant) at every test delay: delay-robust by construction."""
    model_path = f"{p}/runs/{NAME}.zip"
    rows = []
    for d in sorted(set(config.DELAYS + config.LOOP_DS)):       # 0 ... 162, plus 178 and 194
        S, E, R_slow = evaluate(model_path, False, 1.0, 2.0, delay=d, slow_part=True)
        rows.append(dict(delay=d, tau_over_T=d / config.T_NATURAL,
                         S=S, R=1 / S, R_slow=R_slow, energy=E))
        print(f"SB3 defaults, delay {d:>3}:  R = {1 / S:.3f}")

    os.makedirs(f"{p}/results/raw", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{p}/results/raw/results_sb3_defaults_delay.csv", index=False)


if __name__ == "__main__":
    run_sb3_defaults(config.WORK)
    sb3_defaults_delay(config.WORK)