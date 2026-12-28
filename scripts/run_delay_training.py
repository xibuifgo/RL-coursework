import os
import sys
import argparse
import time
import json

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

# Telling python where the oscillator_cpp code is 
sys.path.insert(0, os.environ.get("RLDBS_DIR", "/content/RL-DBS"))

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from src.evaluate import make_env

def train_delay(path, conditions, delays, seeds):

    os.makedirs(f"{path}/runs", exist_ok=True)

    for c in conditions:
        for d in delays:
            for seed in seeds:
                name = f"ppo_{c['tag']}_delay{d}_ppo2_1M_seed{seed}"
                if os.path.exists(f"{path}/runs/{name}.zip"): 
                    print("skip", name)
                    continue

                print("training", name, flush=True)

                train_env = Monitor(make_env(c["cb"], c["amp"], c["beta"], delay=d), filename=f"{path}/runs/{name}_monitor")
                model = PPO("MlpPolicy", train_env, seed=seed, verbose=0,
                            policy_kwargs=dict(net_arch=[64, 64]), **config.PPO2_LIKE)
                ckpt = CheckpointCallback(save_freq=200_000, save_path=f"{path}/runs/ckpt_{name}", name_prefix=name)

                t0 = time.time(); model.learn(total_timesteps=1_000_000, callback=ckpt)
                model.save(f"{path}/runs/{name}.zip")
                with open(f"{path}/runs/{name}_config.json", "w") as f:
                    json.dump({"condition": c["tag"], "cb": c["cb"], "amp": c["amp"], "beta": c["beta"], 
                               "train_delay": d, "tau_over_T": d/162, "seed": seed,
                                "hyperparameters": config.PPO2_LIKE, "net_arch": [64, 64], "total_timesteps": 1_000_000,
                                "training_time_s": time.time() - t0}, f, indent=2)
                print("saved", name, f"({(time.time() - t0) / 60:.0f} min)", flush=True)

def parse_args():
    p = argparse.ArgumentParser(description="Train PPO agents with loop delay")
    p.add_argument("--condition", help="only this condition tag")
    p.add_argument("--delays", type=int, nargs="+", help="only these delays")
    p.add_argument("--seeds", type=int, nargs="+", help="only these seeds")

    a = p.parse_args()

    conditions = config.DELAY_CONDITIONS
    if a.condition:
        conditions = [c for c in config.DELAY_CONDITIONS if c["tag"] == a.condition]
        if not conditions:
            tags = [c["tag"] for c in config.DELAY_CONDITIONS]
            p.error(f"--condition {a.condition} is not in config.DELAY_CONDITIONS {tags}")
    return conditions, a.delays or config.LOOP_DS, a.seeds or config.SEEDS

if __name__ == "__main__":
    conditions, delays, seeds = parse_args()
    train_delay(config.WORK, conditions, delays, seeds)