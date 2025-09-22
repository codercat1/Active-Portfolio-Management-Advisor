import argparse
from pathlib import Path
import pandas as pd
from src.utils.config import load_cfg, project_root

def weekly_prices(df: pd.DataFrame, how="Adj Close"):
    w = df.reset_index().pivot(index="date", columns="ticker", values=how)
    w = w.sort_index().resample("W-FRI").last().ffill().dropna(how="all", axis=1)
    return w

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    args = parser.parse_args()

    cfg = load_cfg(args.cfg)
    root = project_root()
    raw = pd.read_parquet(root / cfg["raw_prices_path"])
    prices_wide = weekly_prices(raw, how="Adj Close")

    long = prices_wide.stack().to_frame("Adj Close")
    long.index.names = ["date","ticker"]

    out = root / cfg["proc_prices_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    long.to_parquet(out)
    print(f"Saved weekly adjusted close to {out} with shape {long.shape}")

if __name__ == "__main__":
    main()
