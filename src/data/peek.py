# src/data/peek.py
import argparse
from pathlib import Path
import pandas as pd
from src.utils.config import load_cfg, project_root

def load_raw(cfg):
    p = project_root() / cfg["raw_prices_path"]
    df = pd.read_parquet(p)                     # MultiIndex (date, ticker)
    df = df.reset_index()                       # -> columns: ['date','ticker',...]
    return df

def load_weekly(cfg):
    p = project_root() / cfg["proc_prices_path"]
    df = pd.read_parquet(p)                     # MultiIndex (date, ticker)
    df = df.reset_index()
    return df

def load_features(cfg):
    p = project_root() / cfg["features_path"]
    df = pd.read_parquet(p)                     # MultiIndex (date, ticker)
    df = df.reset_index()
    return df

def filter_df(df, ticker=None, start=None, end=None, cols=None):
    # normalize datetime
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    if ticker:
        df = df[df["ticker"] == ticker]
    if start:
        df = df[df["date"] >= pd.to_datetime(start)]
    if end:
        df = df[df["date"] <= pd.to_datetime(end)]

    if cols:
        keep = ["date","ticker"] + cols
        keep = [c for c in keep if c in df.columns]
        if keep:
            df = df[keep]
    return df

def info_block(name, df):
    print(f"\n=== {name} ===")
    print(f"rows={len(df):,}  cols={list(df.columns)}")

    if df.empty:
        print("(no rows after filters)")
        return

    if "date" in df.columns:
        try:
            print(f"date range: {df['date'].min().date()} → {df['date'].max().date()}")
        except Exception:
            pass
    if "ticker" in df.columns:
        try:
            n = df["ticker"].nunique()
            samp = df["ticker"].dropna().unique().tolist()[:5]
            print(f"tickers: {n} (e.g., {samp})")
        except Exception:
            pass

    print(df.head(10).to_string(index=False))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--stage", choices=["raw","weekly","features"], required=True)
    ap.add_argument("--ticker", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--cols", default=None, help="comma list; defaults to cfg['features'] when stage=features")
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)

    loader = {"raw": load_raw, "weekly": load_weekly, "features": load_features}[args.stage]
    df = loader(cfg)

    # default columns for features stage if not provided
    cols = None
    if args.cols:
        cols = [c.strip() for c in args.cols.split(",") if c.strip()]
    elif args.stage == "features":
        # show configured features by default if they exist in file
        cols = [c for c in cfg.get("features", []) if c in df.columns]

    df = filter_df(df, ticker=args.ticker, start=args.start, end=args.end, cols=cols)
    info_block(args.stage, df)

if __name__ == "__main__":
    main()
