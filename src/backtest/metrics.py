# src/backtest/metrics.py
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from typing import Dict

def write_equity_csv(path: Path, dates, equity: pd.Series, dd: pd.Series, cost: pd.Series):
    df = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "equity": equity.values,
        "drawdown": dd.values,
        "cost": cost.reindex(equity.index).fillna(0.0).values
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

def write_metrics_json(path: Path, equity_csv_path: Path, summary: Dict[str, float], weekly_ret_net: pd.Series):
    # Build equity & drawdown so by_period has useful values.
    eq = (1.0 + weekly_ret_net).cumprod()
    dd = (eq / eq.cummax() - 1.0)
    by_period = [
        {
            "date": str(d.date()),
            "ret": float(r),
            "dd": float(dd.loc[d]),
            "turnover": float(0.0),  # thread real turnover here if pass it in
        }
        for d, r in weekly_ret_net.items()
    ]
    payload = {
        "equity_curve_csv": str(equity_csv_path).replace("\\", "/"),
        "summary": summary,
        "by_period": by_period
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)

