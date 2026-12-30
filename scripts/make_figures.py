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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src import config

# Folder paths
raw = f"{config.WORK}/results/raw"
out = f"{config.WORK}/figures"
os.makedirs(out, exist_ok=True)

NAMES = {"noCB_beta2":       "Unconstrained",
         "CB_amp1_beta2":    "CB\namp 1\nβ 2",
         "CB_amp1_beta0.01": "CB\namp 1\nβ 0.01",
         "CB_amp3_beta2":    "CB\namp 3\nβ 2",
         "CB_amp3_beta0.01": "CB\namp 3\nβ 0.01"}

plt.rcParams.update({"font.size": 8})

COLOURS = {"noCB_beta2": "#257de0", "CB_amp1_beta2": "#f47230", "CB_amp1_beta0.01": "#00b894",
           "CB_amp3_beta2": "#f2a600", "CB_amp3_beta0.01": "#ee7fac"}


def fig_grid(raw, out):
    df = pd.read_csv(f"{raw}/results_grid_eval.csv")

    # marker = what the agent did, colour = condition
    KINDS = [("o", "Suppresses",             lambda r: r.suppresses),
             ("^", "Stimulates, no suppression", lambda r: r.stimulates and not r.suppresses),
             ("x", "No current",             lambda r: not r.stimulates)]

    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for i, c in enumerate(config.CONDITIONS):
        g = df[df["condition"] == c["tag"]].sort_values("seed")
        for x, r in zip(i + np.array([-0.18, 0, 0.18]), g.itertuples()):
            marker = next(m for m, _, test in KINDS if test(r))
            style = dict(linewidth=1.3) if marker == "x" else dict(edgecolor="white", linewidth=0.6)
            ax.scatter(x, r.R, marker=marker, s=22 if marker == "x" else 30,
                       color=COLOURS[c["tag"]], zorder=3, **style)

    # legend for the markers, in grey because colour means condition
    for marker, label, _ in KINDS:
        ax.scatter([], [], marker=marker, s=22, color="#666666", label=label)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=6.5, frameon=False,
              handletextpad=0.1, columnspacing=0.8)

    ax.axhline(1, color="grey", ls="--", lw=0.8)
    ax.text(-0.4, 1.02, "no effect (R = 1)", color="grey", fontsize=7)

    ax.set_xticks(range(len(config.CONDITIONS)))
    ax.set_xticklabels([NAMES[c["tag"]] for c in config.CONDITIONS], fontsize=7)
    ax.set_ylabel("Residual synchrony R")
    ax.set_ylim(0, 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", lw=0.5)

    fig.savefig(f"{out}/fig_grid.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/fig_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_constant_sweep(raw, out):

    sweep = pd.read_csv(f"{raw}/results_dc_input_FULL_SWEEP.csv").sort_values("constant")
    agents = pd.read_csv(f"{raw}/results_delay_strategies.csv")
    agents = agents[agents["condition"] == "noCB_beta2"]

    fig, ax = plt.subplots(figsize=(3.5, 2.4))

    ax.plot(sweep["constant"], sweep["R"], color="#191919", lw=1.4, label="Constant input", zorder=2)

    for lab, marker, colour, name in [("DC", "o", "#257de0", "Agent: constant offset"),
                                    ("Time-varying", "^", "#f47230", "Agent: time-varying")]:
        g = agents[agents["label"] == lab]
        ax.scatter(g["mean_u"], g["R"], marker=marker, s=28, color=colour,
                edgecolor="white", linewidth=0.6, label=name, zorder=3)

    ax.annotate("×4", (1, 0), xytext=(-14, 6), textcoords="offset points", color="grey", fontsize=7)
    ax.annotate("drifting offset", (-0.45, 0.12), xytext=(-28, 9), textcoords="offset points",
                color="grey", fontsize=7)

    ax.axhline(1, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("Constant input c / agent mean action")
    ax.set_ylabel("Residual synchrony R")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.05, 2.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7, frameon=False)

    fig.savefig(f"{out}/fig_constant_sweep.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/fig_constant_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_delay_tt(path, out):
    # which agents stimulate at all (pre-set criterion: energy > 0.001 without delay)
    grid = pd.read_csv(f"{path}/results_grid_eval.csv")
    stim = {(r.condition, r.seed): bool(r.stimulates) for r in grid.itertuples()}

    df = pd.read_csv(f"{path}/results_delay_testtime.csv")

    panels = [("Unconstrained", ["noCB_beta2"]),
              ("Charge-balanced", ["CB_amp1_beta2", "CB_amp1_beta0.01",
                                   "CB_amp3_beta2", "CB_amp3_beta0.01"])]

    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)

    for ax, (title, tags) in zip(axs, panels):
        for tag in tags:
            labelled = False
            for seed, g in df[df["condition"] == tag].groupby("seed"):
                g = g.sort_values("tau_over_T")
                if stim[(tag, seed)]:
                    # stimulating agent: coloured, one legend entry per condition
                    ax.plot(g["tau_over_T"], g["R"], color=COLOURS[tag], lw=1.1,
                            marker="o", ms=3, mec="white", mew=0.5,
                            label=None if labelled else NAMES[tag].replace("\n", " "))
                    labelled = True
                else:
                    # agent that never stimulated: faint grey, no legend entry
                    ax.plot(g["tau_over_T"], g["R"], color="#bbbbbb", lw=0.8, alpha=0.6, zorder=1)

        # once per panel
        ax.axhline(1, color="grey", ls="--", lw=0.8)
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlabel("Loop delay τ / T")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", lw=0.5)

    # the SB3-defaults agent: a learned constant, unaffected by delay
    sb3 = pd.read_csv(f"{path}/results_sb3_defaults_delay.csv").sort_values("delay")
    sb3 = sb3[sb3["delay"] <= 162]                      # same range as the other agents
    axs[0].plot(sb3["delay"] / config.T_NATURAL, sb3["R"], color="#191919", lw=1.1, ls=":",
                marker="s", ms=3, label="SB3 defaults (constant offset)")

    # one legend entry standing for all the grey lines
    axs[1].plot([], [], color="#bbbbbb", lw=0.8, label="Did not stimulate")

    axs[0].set_ylabel("Residual synchrony R")
    axs[0].set_ylim(0, 1.5)
    axs[0].legend(loc="center right", fontsize=6.5, frameon=False)

    axs[1].legend(loc="lower right", fontsize=6.5, frameon=False)

    fig.tight_layout()
    fig.savefig(f"{out}/fig_delay_testtime.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/fig_delay_testtime.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_delay_trained(path, out):

    df = pd.read_csv(f"{path}/results_delay_trained.csv")
    delays = sorted(df["delay"].unique())
    groups = [("without delay", "Trained without delay", "#999999"),
              ("with delay",    "Trained with the delay", "#257de0")]

    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True, gridspec_kw=dict(width_ratios=[2, 1]))
    panels = [("noCB_beta2", "Unconstrained"),
              ("CB_amp3_beta0.01", "Charge-balanced")]

    for ax, (cond, title) in zip(axs, panels):
        sub = df[df["condition"] == cond]
        delays = sorted(sub["delay"].unique())
        for j, (key, label, colour) in enumerate(groups):
            for i, d in enumerate(delays):
                g = sub[(sub["train"] == key) & (sub["delay"] == d)]
                x = i + (j - 0.5) * 0.3 + np.random.default_rng(10 * i + j).uniform(-0.05, 0.05, len(g))                             
                ax.scatter(x, g["R"], s=25, color=colour, edgecolor="white", linewidth=0.6,
                        label=label if i == 0 else None, zorder=3)             

        # styling for EACH panel (inside the loop)
        ax.set_title(title, loc="left", fontsize=8)
        ax.axhline(1, color="grey", ls="--", lw=0.8)
        ax.set_xticks(range(len(delays)))
        ax.set_xticklabels([f"{d}\n({d / config.T_NATURAL:.1f} T)" for d in delays], fontsize=7)
        ax.set_xlabel("Delay (steps)")
        ax.set_ylim(-0.05, 2.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", lw=0.5)

    # things only the LEFT panel needs (after the loop)
    axs[0].set_ylabel("Residual synchrony R")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0),
           ncol=2, fontsize=7, frameon=False)
    axs[0].annotate("×2", (2 + 0.15, 0), xytext=(6, 4), textcoords="offset points", fontsize=7, color="grey")

    fig.savefig(f"{out}/fig_delay_trained.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/fig_delay_trained.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_checkpoints(path, out):
    delayed = pd.read_csv(f"{path}/results_checkpoints.csv")
    free = pd.read_csv(f"{path}/results_checkpoints_no_delay.csv")
    free["delay"] = 0
    df = pd.concat([delayed, free])

    # rows = agents (delay-trained first, then delay-free), columns = checkpoints
    grid = df.pivot_table(index=["delay", "seed"], columns="steps", values="R")
    order = [k for k in grid.index if k[0] != 0] + [k for k in grid.index if k[0] == 0]
    grid = grid.loc[order]

    # blue = suppressed, light grey = no effect (R = 1), red = amplified
    cmap = LinearSegmentedColormap.from_list("R", ["#1b64be", "#efefef", "#ec4647"])
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=max(2.1, grid.values.max()))

    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    im = ax.imshow(grid.values, cmap=cmap, norm=norm, aspect="auto")

    # the value in each cell, white on dark cells
    for (r, c), v in np.ndenumerate(grid.values):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6,
                color="white" if (v < 0.3 or v > 1.8) else "#191919")

    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels(["1M" if s == 1_000_000 else f"{s // 1000}k" for s in grid.columns])
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels([f"τ {d}, seed {s}" if d else f"no delay, seed {s}" for d, s in grid.index],
                       fontsize=7)
    ax.set_xlabel("Training steps (checkpoint)")

    # white line between the delay-trained and delay-free agents
    n_delayed = sum(1 for k in grid.index if k[0] != 0)
    ax.axhline(n_delayed - 0.5, color="white", lw=2)

    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Residual synchrony R")
    cb.outline.set_visible(False)

    fig.savefig(f"{out}/fig_checkpoints.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/fig_checkpoints.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_traces(raw, out, start=1000, stop=1800):


    df = pd.read_csv(f"{raw}/results_traces.csv")
    agents = list(dict.fromkeys(df["agent"]))           

    ratios = [1, 1, 0.45] * len(agents)
    fig, axs = plt.subplots(len(ratios), 1, figsize=(7.16, 1.9 * len(agents)), sharex=True,
                            gridspec_kw=dict(height_ratios=ratios, hspace=0.12))

    for k, name in enumerate(agents):
        g = df[(df["agent"] == name) & (df["step"] >= start) & (df["step"] < stop)]
        t = g["step"] / config.T_NATURAL                
        R = g["R"].iloc[0]
        # grey = does not stimulate, blue = suppresses, orange = amplifies
        if g["energy"].iloc[0] <= 0.001:
            colour = "#888888"
        else:
            colour = "#257de0" if R < 1 else "#f47230"
        ax_u, ax_x, gap = axs[3 * k], axs[3 * k + 1], axs[3 * k + 2]

        ax_u.plot(t, g["u"], color=colour, lw=0.6)
        peak = g["u"].abs().max()
        lim = max(peak, 0.5)          # so an inactive agent's tiny u looks flat
        ax_u.set_ylim(-1.2 * lim, 1.2 * lim)
        ax_u.set_yticks([-lim, 0, lim])
        ax_u.set_yticklabels([f"{-lim:.2g}", "0", f"{lim:.2g}"])
        ax_u.set_ylabel("u", rotation=0, labelpad=8)
        ax_u.set_title(f"{name}   R = {R:.2f},  max |u| = {peak:.2g}", loc="left", fontsize=8, pad=3)

        # mean field:
        ax_x.plot(t, g["x"], color="#191919", lw=0.9)
        for level in (-1.08, 1.08):                
            ax_x.axhline(level, color="grey", ls="--", lw=0.6)
        ax_x.set_ylim(-2.6, 2.6)
        ax_x.set_yticks([-2, 0, 2])
        ax_x.set_ylabel("X", rotation=0, labelpad=8)

        for ax in (ax_u, ax_x):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
        gap.set_visible(False)

    axs[3 * len(agents) - 2].set_xlabel("Time since stimulation began (cycles of the natural period T)")
    axs[3 * len(agents) - 2].tick_params(labelbottom=True)
    fig.savefig(f"{out}/fig_traces.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/fig_traces.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_grid(raw, out)
    fig_constant_sweep(raw, out)
    fig_delay_tt(raw, out)
    fig_delay_trained(raw, out)
    fig_checkpoints(raw, out)
    fig_traces(raw, out)