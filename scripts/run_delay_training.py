import os
import sys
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

def train_delay(path):

    for c in config.DELAY_CONDITIONS:
        for d in config.LOOP_DS:
            for seed in config.SEEDS:
                name = f"ppo_{c['tag']}_delay{d}_ppo2_1M_seed{seed}"
                if os.path.exists(f"{path}/runs/{name}.zip"): print("skip", name); continue
                train_env = Monitor(make_env(c["cb"], c["amp"], c["beta"], delay=d), filename=f"{path}/runs/{name}_monitor")
                model = PPO("MlpPolicy", train_env, seed=seed, verbose=0,
                            policy_kwargs=dict(net_arch=[64, 64]), **config.PPO2_LIKE)
                ckpt = CheckpointCallback(save_freq=200_000, save_path=f"{path}/runs/ckpt_{name}", name_prefix=name)
                t0 = time.time(); model.learn(total_timesteps=1_000_000, callback=ckpt)
                model.save(f"{path}/runs/{name}.zip")
                with open(f"{path}/runs/{name}_config.json", "w") as f:
                    json.dump({"condition": c["tag"], "train_delay": d, "tau_over_T": d/162, "seed": seed,
                                "hyperparameters": config.PPO2_LIKE, "net_arch": [64, 64], "total_timesteps": 1_000_000,
                                "training_time_s": time.time() - t0}, f, indent=2)
                print("saved", name)

if __name__ == "__main__":
    train_delay(config.WORK)