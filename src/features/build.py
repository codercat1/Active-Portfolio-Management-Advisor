# src/features/build.py
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from src.utils.config import load_cfg, project_root

def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    prices: long MultiIndex (date, ticker) with column 'Adj Close' (weekly W-FRI).
    Returns: long MultiIndex (date, ticker) with columns drawn from cfg["features"].
    """
    # wide (dates x tickers)
    s = prices["Adj Close"].unstack("ticker").sort_index()

    # weekly simple returns
    rets = s.pct_change()

    # --- momentum features (existing)
    f = {
        "ret_4":  s.pct_change(4),    # ~1m momentum (weekly)
        "ret_26": s.pct_change(26),   # ~6m momentum (weekly)
        # NEW:
        "ret_52": s.pct_change(52),   # ~12m momentum (weekly)
    }

    # --- volatility (existing 1m; add ~1 quarter / 13 weeks)
    f["vol_4"]  = rets.rolling(window=4,  min_periods=4).std(ddof=0)
    f["vol_13"] = rets.rolling(window=13, min_periods=13).std(ddof=0)  # NEW

    # --- drawdown (unchanged; require full 52 weeks)
    roll_max_52 = s.rolling(window=52, min_periods=52).max()
    f["dd_1y"]  = s / roll_max_52 - 1.0

    # combine into multiindex columns (feature, ticker)
    feat = pd.concat(f, axis=1)

    # stack tickers into index → long (date, ticker) with plain feature columns
    try:
        out = feat.stack(level=1, future_stack=True)
    except TypeError:
        out = feat.stack(level=1)
    out.index.names = ["date", "ticker"]

    # keep rows unless *all* features are NaN
    out = out.sort_index().dropna(how="all")

    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    args = parser.parse_args()

    cfg = load_cfg(args.cfg)
    root = project_root()

    prices = pd.read_parquet(root / cfg["proc_prices_path"])
    all_feat = compute_features(prices)

    # only keep requested features (order matters downstream)
    want = [c for c in cfg["features"] if c in all_feat.columns]
    feat = all_feat[want]

    path = root / cfg["features_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(path)
    print(f"Saved features to {path} with shape {feat.shape} and columns {list(feat.columns)}")

if __name__ == "__main__":
    main()
