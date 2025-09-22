import pandas as pd, math

def metrics(path, start="2021-01-01", end="2024-12-31"):
    df = pd.read_csv(path, parse_dates=["date"]).query("@start<=date<=@end")
    eq = df["equity"]; r = eq.pct_change().fillna(0.0)
    W=52; years=len(r)/W
    ann=((1+r).prod())**(1/years)-1 if years>0 else 0.0
    sd=float(r.std(ddof=0))
    sharpe=(float(r.mean())/sd)*math.sqrt(W) if sd>0 else 0.0
    maxdd=float((eq/eq.cummax()-1).min())
    cost=float(df["cost"].sum())
    return ann, sharpe, maxdd, cost

for name in ["EW","MOM"]:
    a,s,m,c = metrics(f"artifacts/equity_baseline_{name}.csv")
    print(f"{name} ann={a:.2%} sharpe={s:.2f} maxDD={m:.2%} costDrag={c:.4f}")
