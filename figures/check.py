import pandas as pd
df = pd.read_csv("results/raw/results_traces.csv")
for name, g in df.groupby("agent", sort=False):
    x = g[g.step >= 500]["x"]
    slow = x.rolling(20, center=True).mean()          # removes the step-by-step flipping
    print(f"{name:32s} std X = {x.std():.2f}   std of slow part = {slow.std():.2f}")