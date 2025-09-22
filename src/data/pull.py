import argparse
from pathlib import Path
import pandas as pd
from src.utils.config import load_cfg, project_root

import yfinance as yf


def read_universe(path: Path):
    with open(path, "r") as f:
        return [ln.strip() for ln in f if ln.strip()]

def save_parquet(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    args = parser.parse_args()

    cfg = load_cfg(args.cfg)
    root = project_root()
    tickers = read_universe(root / cfg["universe_file"])

    data = yf.download(
        tickers=tickers,
        start=cfg["train_start"],
        end=cfg["test_end"],
        auto_adjust=False,
        group_by='ticker',
        threads=True,
        progress=False,
    )

    frames = []
    for t in tickers:
        try:
            # Typical multi-ticker case: MultiIndex columns (ticker, field)
            sub = data.xs(t, axis=1, level=0)
        except (KeyError, ValueError):
            # Single-ticker or odd Yahoo response.
            if isinstance(data, pd.DataFrame) and set(["Open","High","Low","Close","Adj Close","Volume"]).issubset(set(data.columns)):
                sub = data.copy()
            else:
                print(f"[warn] no data for {t}, skipping.")
                continue

        sub = sub.rename_axis(index="date").reset_index()
        sub["ticker"] = t
        frames.append(sub)

    if not frames:
        raise SystemExit("No data downloaded — check universe file and dates.")

    long = pd.concat(frames, axis=0, ignore_index=True).set_index(["date","ticker"]).sort_index()
    save_parquet(long, root / cfg["raw_prices_path"])
    print(f"Saved raw to {root / cfg['raw_prices_path']} with shape {long.shape}")


if __name__ == "__main__":
    main()
