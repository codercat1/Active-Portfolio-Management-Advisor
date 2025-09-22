import math
import pandas as pd
import yfinance as yf
from src.utils.config import load_cfg, project_root
from src.backtest.engine import (
    load_weekly_prices, weekly_returns, build_weights_equal_weight,
    first_week_of_month, equity_curve
)

cfg = load_cfg("config/project.yaml"); root = project_root()

# EW equity from your pipeline
prices = load_weekly_prices(root / cfg["proc_prices_path"])   # wide weekly Adj Close
rets   = weekly_returns(prices)
rebal  = first_week_of_month(prices.index)
ew_w   = build_weights_equal_weight(prices, rebal, cfg["weight_cap"])
ew_eq  = equity_curve((ew_w.shift(1) * rets).sum(axis=1).fillna(0.0))  # Series

# SPY (auto-adjusted 'Close')
start = str(prices.index.min().date())
end   = str(prices.index.max().date())
spy_df = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
spy_px = spy_df["Close"] if "Close" in spy_df.columns else spy_df.squeeze("columns")
spy_w  = spy_px.resample("W-FRI").last().ffill()
spy_eq = (1 + spy_w.pct_change().fillna(0.0)).cumprod()

# Align to the same weekly dates
idx    = ew_eq.index.intersection(spy_eq.index)
ew_eq  = ew_eq.reindex(idx)
spy_eq = spy_eq.reindex(idx)

print("Final equity (aligned period):")
print("  EW :", ew_eq.iloc[-1].item() if hasattr(ew_eq.iloc[-1], "item") else float(ew_eq.iloc[-1]))
print("  SPY:", spy_eq.iloc[-1].item() if hasattr(spy_eq.iloc[-1], "item") else float(spy_eq.iloc[-1]))

def metrics_from_equity(eq, start="2021-01-01", end="2024-12-31"):
    if isinstance(eq, pd.DataFrame): eq = eq.squeeze("columns")
    seg = eq.loc[(eq.index>=start) & (eq.index<=end)]
    r = seg.pct_change().fillna(0.0)
    W = 52.0
    years = len(r)/W
    sd = float(r.std(ddof=0))
    ann = ((1+r).prod())**(1/years)-1 if years>0 else 0.0
    sharpe = (float(r.mean())/sd)*math.sqrt(W) if sd>0 else 0.0
    maxdd = float((seg/seg.cummax() - 1.0).min())
    return ann, sharpe, maxdd

for name, eq in [("EW", ew_eq), ("SPY", spy_eq)]:
    ann, sh, dd = metrics_from_equity(eq)
    print(f"{name} 2021–2024  ann={ann:.2%}  sharpe={sh:.2f}  maxDD={dd:.2%}")
