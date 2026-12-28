import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Telling python where repo code is
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config 

def fig_traces(path, out, start=1000, stop=1800):
    """Stimulation u (top) and mean field X (bottom) for each agent in results_traces.csv,
    over the same window of agent steps, after the switch-on transient."""
    df = pd.read_csv(f"{path}/results_traces.csv")
    agents = list(dict.fromkeys(df["agent"]))           

    ratios = [1, 1, 0.45] * len(agents)
    fig, axs = plt.subplots(len(ratios), 1, figsize=(7.16, 1.9 * len(agents)), sharex=True,
                            gridspec_kw=dict(height_ratios=ratios, hspace=0.12))

    for k, name in enumerate(agents):
        g = df[(df["agent"] == name) & (df["step"] >= start) & (df["step"] < stop)]
        t = g["step"] / config.T_NATURAL                
        R = g["R"].iloc[0]
        colour = "#257de0" if R < 1 else "#f47230"      
        ax_u, ax_x, gap = axs[3 * k], axs[3 * k + 1], axs[3 * k + 2]

        ax_u.plot(t, g["u"], color=colour, lw=0.6)
        peak = g["u"].abs().max()
        ax_u.set_ylim(-1.2 * peak, 1.2 * peak)
        ax_u.set_yticks([-peak, 0, peak])
        ax_u.set_yticklabels([f"{-peak:.2g}", "0", f"{peak:.2g}"])
        ax_u.set_ylabel("u", rotation=0, labelpad=8)
        ax_u.set_title(f"{name}   R = {R:.2f},  max |u| = {peak:.2g}", loc="left", fontsize=8, pad=3)

        # mean field:
        ax_x.plot(t, g["x"], color="#191919", lw=0.8)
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