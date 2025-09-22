# tools/compare_variants_testwindow.py
import pandas as pd, math, pathlib as p

def metrics(path, start="2021-01-01", end="2024-12-31"):
    df = pd.read_csv(path, parse_dates=["date"]).query("@start<=date<=@end")
    eq = df["equity"]; r = eq.pct_change().fillna(0.0)
    W=52; years=len(r)/W
    ann=((1+r).prod())**(1/years)-1 if years>0 else 0.0
    sd=float(r.std(ddof=0)); sharpe=(float(r.mean())/sd)*math.sqrt(W) if sd>0 else 0.0
    maxdd=float((eq/eq.cummax()-1).min()); cost=float(df.get("cost",0.0).sum())
    return ann, sharpe, maxdd, cost

rows=[]
base = p.Path("artifacts/variants")
for tag in ["conservative","balanced","aggressive"]:
    path = base / tag / "equity_rl_policy.csv"
    a,s,m,c = metrics(path)
    rows.append((tag.upper(),a,s,m,c))

print("| Variant | Ann. Return | Sharpe | Max DD | Cost Drag |")
print("|---|---:|---:|---:|---:|")
for tag,a,s,m,c in rows:
    print(f"| {tag} | {a:.2%} | {s:.2f} | {m:.2%} | {c:.4f} |")
