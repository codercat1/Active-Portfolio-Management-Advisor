# import json, pandas as pd, math

# def metrics_from_equity_csv(path, start="2021-01-01", end="2024-12-31"):
#     df = pd.read_csv(path, parse_dates=["date"]).query("@start<=date<=@end")
#     eq = df["equity"]; r = eq.pct_change().fillna(0.0)
#     W=52; years=len(r)/W
#     ann=((1+r).prod())**(1/years)-1 if years>0 else 0.0
#     sd=float(r.std(ddof=0))
#     sharpe=(float(r.mean())/sd)*math.sqrt(W) if sd>0 else 0.0
#     maxdd=float((eq/eq.cummax()-1).min())
#     cost=float(df.get("cost", 0.0).sum())
#     return ann, sharpe, maxdd, cost

# rows=[]
# for name in ["EW","MOM","RL"]:
#     path = f"artifacts/equity_baseline_{name}.csv" if name!="RL" else "artifacts/equity_rl_policy.csv"
#     a,s,m,c = metrics_from_equity_csv(path)
#     rows.append((name,a,s,m,c))

# print("| Strategy | Ann. Return | Sharpe | Max DD | Cost Drag |")
# print("|---|---:|---:|---:|---:|")
# for name,a,s,m,c in rows:
#     print(f"| {name} | {a:.2%} | {s:.2f} | {m:.2%} | {c:.4f} |")

# tools/rl_baseline_comparison.py
import math, sys
from pathlib import Path
import pandas as pd

# Test window used in your report
START = "2021-01-01"
END   = "2024-12-31"

def metrics(csv_path: Path, start=START, end=END):
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    if df.empty:
        return 0.0, 0.0, 0.0, 0.0
    eq = df["equity"].astype(float)
    r  = eq.pct_change().fillna(0.0)
    W = 52
    years  = len(r)/W if len(r) else 0
    ann    = ((1+r).prod())**(1/years) - 1 if years > 0 else 0.0
    sd     = float(r.std(ddof=0))
    sharpe = (float(r.mean())/sd)*math.sqrt(W) if sd > 0 else 0.0
    maxdd  = float((eq/eq.cummax() - 1).min())
    cost   = float(df["cost"].sum()) if "cost" in df.columns else 0.0
    return ann, sharpe, maxdd, cost

def main():
    rows = []
    entries = [
        ("EW",        Path("artifacts/equity_baseline_EW.csv")),
        ("MOM",       Path("artifacts/equity_baseline_MOM.csv")),
        ("RL (latest)", Path("artifacts/equity_rl_policy.csv")),
        #  frozen defensive snapshot:
        # ("RL_DEF (frozen defensive)", Path("artifacts/variants/defensive_final/equity_rl_policy.csv")),
    ]

    for name, p in entries:
        if not p.exists():
            print(f"[skip] {name}: not found at {p}", file=sys.stderr)
            continue
        a, s, m, c = metrics(p)
        rows.append((name, a, s, m, c))

    print("| Strategy | Ann. Return | Sharpe | Max DD | Cost Drag |")
    print("|---|---:|---:|---:|---:|")
    for name, a, s, m, c in rows:
        print(f"| {name} | {a:.2%} | {s:.2f} | {m:.2%} | {c:.4f} |")

if __name__ == "__main__":
    main()

