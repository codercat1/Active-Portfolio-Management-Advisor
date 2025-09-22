# tools/metrics_compare_multi.py
import math
import pandas as pd
from pathlib import Path

START="2021-01-01"; END="2024-12-31"

def metrics(path):
    if not Path(path).exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[(df["date"] >= START) & (df["date"] <= END)]
    if df.empty:
        return None
    eq = df["equity"].astype(float)
    r = eq.pct_change().fillna(0.0)
    W=52
    years=len(r)/W if len(r) else 0
    ann=((1+r).prod())**(1/years)-1 if years>0 else 0.0
    sd=float(r.std(ddof=0))
    sharpe=(float(r.mean())/sd)*math.sqrt(W) if sd>0 else 0.0
    maxdd=float((eq/eq.cummax()-1).min())
    cost=float(df.get("cost",0.0).sum())
    return ann, sharpe, maxdd, cost

rows=[]
for name, path in [
    ("EW",  "artifacts/equity_baseline_EW.csv"),
    ("MOM", "artifacts/equity_baseline_MOM.csv"),
    ("RL Linear", "artifacts/equity_rl_linear.csv"),
    ("RL MLP",    "artifacts/equity_rl_mlp.csv"),
]:
    m = metrics(path)
    if m:
        a,s,dd,c = m
        rows.append((name, a, s, dd, c))

print("| Strategy | Ann. Return | Sharpe | Max DD | Cost Drag |")
print("|---|---:|---:|---:|---:|")
for name, a, s, dd, c in rows:
    print(f"| {name} | {a:.2%} | {s:.2f} | {dd:.2%} | {c:.4f} |")
