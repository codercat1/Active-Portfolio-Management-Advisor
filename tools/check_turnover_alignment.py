from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from src.utils.config import load_cfg, project_root
from src.backtest.engine import load_weekly_prices, first_week_of_month

EPS = 1e-12

def union_turn(a: pd.Series, b: pd.Series) -> float:
    idx = a.index.union(b.index)
    A = a.reindex(idx).fillna(0.0)
    B = b.reindex(idx).fillna(0.0)
    return 0.5 * (A - B).abs().sum()

def main():
    ap = argparse.ArgumentParser(
        description="Check that non-zero weekly turnover only occurs on monthly rebalance weeks."
    )
    ap.add_argument("--cfg", default="config/project.yaml", help="Path to project YAML.")
    ap.add_argument("--weights", required=True, help="Path to weights CSV to check (e.g., artifacts/ship_.../weights_rl_policy.csv).")
    ap.add_argument("--show_last", type=int, default=12, help="How many most-recent non-zero turnover weeks to print.")
    ap.add_argument("--export_csv", default=None, help="Optional path to write a CSV of all non-zero turnover weeks.")
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    root = project_root()

    # 1) Load weights (weekly index expected)
    w = pd.read_csv(args.weights, parse_dates=["date"])
    w = w.pivot(index="date", columns="ticker", values="weight").sort_index().fillna(0.0)

    # 2) Compute week-to-week union turnover
    rows = []
    idx = w.index
    for d0, d1 in zip(idx[:-1], idx[1:]):
        t = float(union_turn(w.loc[d0], w.loc[d1]))
        if t > EPS:
            rows.append({"from": d0, "to": d1, "turnover": t})

    nz = pd.DataFrame(rows)
    print(f"Weights file: {Path(args.weights).resolve()}")
    print(f"Non-zero turnover weeks found: {len(nz):,}")

    # 3) Compute actual monthly rebalance dates from prices (first week-of-month)
    prices_wide = load_weekly_prices(root / cfg["proc_prices_path"])
    rebal_dates = first_week_of_month(prices_wide.index)
    rebal_str = set(d.strftime("%Y-%m-%d") for d in rebal_dates)

    # 4) Check alignment: a turnover is considered aligned if its 'to' date is a first-week-of-month
    if not nz.empty:
        nz["to_str"] = nz["to"].dt.strftime("%Y-%m-%d")
        nz["aligned_to_month_rebalance"] = nz["to_str"].isin(rebal_str)
        misaligned = nz[~nz["aligned_to_month_rebalance"]]
    else:
        misaligned = pd.DataFrame(columns=["from","to","turnover","to_str","aligned_to_month_rebalance"])

    # 5) Print summary
    aligned_count = len(nz) - len(misaligned)
    print(f"Aligned with monthly rebalances: {aligned_count:,}  |  Misaligned: {len(misaligned):,}")

    if not nz.empty:
        print("\nMost recent non-zero turnover weeks:")
        tail = nz.tail(args.show_last).copy()
        tail["to_is_month_rebal"] = tail["to_str"].isin(rebal_str)
        print(tail[["from","to","turnover","to_is_month_rebal"]])

    if len(misaligned):
        print("\n Misaligned weeks (turnover not on monthly rebal date):")
        print(misaligned[["from","to","turnover"]].head(20))  # show first 20 to keep output sane
    else:
        print("\n All non-zero turnover lines up with first-week-of-month rebalances.")

    # 6) Optional CSV export
    if args.export_csv:
        out = Path(args.export_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        nz.to_csv(out, index=False)
        print(f"\nSaved all non-zero turnover rows to: {out.resolve()}")

if __name__ == "__main__":
    main()
