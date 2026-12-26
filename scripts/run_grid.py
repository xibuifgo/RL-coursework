import os
import sys

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config
from train import train


def run_grid(path, conditions, params):

    # Create run folder if it doesn't exist
    os.makedirs(f"{path}/runs", exist_ok=True)

    for c in conditions:
        for seed in config.SEEDS:
            train(path, c, params, seed)

if __name__ == "__main__":
    run_grid(config.WORK, config.CONDITIONS, config.PPO2_LIKE)