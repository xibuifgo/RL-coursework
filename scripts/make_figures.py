import os 
import sys 

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config

# Folder paths
raw = f"{config.WORK}/results/raw"
out = f"{config.WORK}/figures"
os.makedirs(out, exist_ok=True)


def fig_grid(raw, out):

    df = pd.read_csv(f"{raw}/results_grid_eval.csv")
    df["R"] = 1/df["S"]

    fig, ax = plt.subplots(figsize=(3.5, 2.2))

    for i, c in enumerate(config.CONDITIONS):

        g = df[df["condition"] == c["tag"]]
        ax.scatter([i] * len(g), g["R"])

    ax.set_xticks(range(len(config.CONDITIONS)))
    ax.set_xticklabels([c["tag"] for c in config.CONDITIONS])

    ax.axhline(1, color="grey", ls="--")          # R = 1: no effect
    ax.set_ylabel("Residual synchrony R")
    fig.savefig(f"{out}/fig_grid.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/fig_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_grid(raw, out)