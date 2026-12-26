import json
import time
import os
import sys

# Telling python where the oscillator_cpp code is 
sys.path.insert(0, os.environ.get("RLDBS_DIR", "/content/RL-DBS"))

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from src.wrappers import ChargeBalancedWrapper, DelayWrapper
from src.osc_env_gymnasium import oscillatorEnv
from src.evaluate import make_env
from src import config


def train(path, c, params, seed):   

    # Create run folder if it doesn't exist
    os.makedirs(f"{path}/runs", exist_ok=True)


    name = config.model_name(c["tag", seed])
    if os.path.exists(config.model_path(path, c["tag"], seed)):
        print("skip (already done):", name)
        return

    train_env = Monitor(make_env(c["cb"], c["amp"], c["beta"]), filename=f"{path}/runs/{name}_monitor")
    model = PPO("MlpPolicy", train_env, seed=seed, verbose=0,
                policy_kwargs=dict(net_arch=config.NET_ARCH), **params)
    ckpt = CheckpointCallback(save_freq=config.CKPT_EVERY, save_path=f"{path}/runs/ckpt_{name}", name_prefix=name)
    t0 = time.time()
    model.learn(total_timesteps=config.TOTAL_TIMESTEPS, callback=ckpt)
    model.save(config.model_path(path, c["tag"], seed))
    with open(f"{path}/runs/{name}_config.json", "w") as f:
        json.dump({"condition": c["tag"], "charge_balanced": c["cb"], "amplitude": c["amp"],
                "beta": c["beta"], "seed": seed, "hyperparameters": params,
                "net_arch": config.NET_ARCH, "total_timesteps": config.TOTAL_TIMESTEPS,
                "training_time_s": time.time() - t0}, f, indent=2)
    print("saved:", name, f"({(time.time() - t0)/60:.0f} min)")