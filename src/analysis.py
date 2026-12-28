import numpy as np
from src import config

SLOW_WINDOW = 10

def slow(x, w=SLOW_WINDOW):
    return np.convolve(np.asarray(x), np.ones(w)/w, mode="valid")

def strat_metrics(u, T=config.T_NATURAL):

    mean_abs_u = np.mean(np.abs(u))
    mean_u = np.mean(u)
    std_u = np.std(u)

    pos = u > 0
    crossings = np.sum(pos[1:] != pos[:-1])
    period = 2 * len(u) / crossings if crossings > 0 else np.nan
    period_T = period / T 

    ratio = std_u / mean_abs_u if mean_abs_u > 0 else np.nan  

    if mean_abs_u < 0.001:
        label="Inactive"
    elif std_u < 0.2*mean_abs_u and mean_abs_u > 0.05:
        label="DC"
    else:
        label = "Time-varying"

    return dict(mean_abs_u=mean_abs_u, std_u=std_u, mean_u=mean_u,
                ratio=ratio, sat_frac=np.mean(np.abs(u) > 0.99), period_T=period_T, crossings=crossings, label=label)