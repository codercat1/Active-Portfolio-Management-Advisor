# src/backtest/run_baselines.py
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from src.utils.config import load_cfg, project_root
from src.backtest.engine import (
    load_weekly_prices, load_features, weekly_returns,
    first_week_of_month, build_weights_equal_weight,
    build_weights_momentum_top_decile, portfolio_returns,
    equity_curve, drawdown, summarize_metrics
)
from src.backtest.metrics import write_equity_csv, write_metrics_json
from src.backtest.plots import plot_equity

def save_weights_csv(path: Path, weights: pd.DataFrame):
    long = weights.stack().rename("weight").reset_index()
    long.to_csv(path, index=False)

def run_one(name: str, prices_wide: pd.DataFrame, features_long: pd.DataFrame, cfg: dict, outdir: Path):
    rets = weekly_returns(prices_wide)
    rebalance_dates = first_week_of_month(prices_wide.index)

    tcap = cfg.get("turnover_cap")  # may be None

    if name == "EW":
        weights = build_weights_equal_weight(
            prices_wide, rebalance_dates, cfg["weight_cap"], turnover_cap=tcap
        )
    elif name == "MOM":
        weights = build_weights_momentum_top_decile(
            prices_wide, features_long, rebalance_dates, cfg["weight_cap"],
            feature_name="ret_26", top_frac=0.10, turnover_cap=tcap
        )
    else:
        raise ValueError(f"Unknown baseline {name}")

    # now returns (net_ret, cost, turnover)
    port_ret_net, cost, turnover = portfolio_returns(rets, weights, rebalance_dates, cfg["cost_bps"])
    eq = equity_curve(port_ret_net)
    dd = drawdown(eq)
    summary = summarize_metrics(port_ret_net, cost, turnover)

    # Save artifacts
    w_path = outdir / f"weights_baseline_{name}.csv"
    e_path = outdir / f"equity_baseline_{name}.csv"
    m_path = outdir / f"metrics_baseline_{name}.json"
    fig_path = Path("figures") / f"baseline_{name}_equity.png"

    save_weights_csv(w_path, weights)
    write_equity_csv(e_path, port_ret_net.index, eq, dd, cost)
    write_metrics_json(m_path, e_path, summary, port_ret_net)
    plot_equity(eq, dd, fig_path, f"Baseline {name} — Equity & Drawdown")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    root = project_root()

    prices_wide = load_weekly_prices(root / cfg["proc_prices_path"])
    features_long = load_features(root / cfg["features_path"])

    # Trim start so ret_26 exists (matches MOM feature)
    FEATURE_FOR_TRIM = "ret_26"
    f_wide = features_long[FEATURE_FOR_TRIM].unstack("ticker").reindex(prices_wide.index)
    first_valid_dt = f_wide.dropna(how="all").index.min()
    prices_wide = prices_wide[prices_wide.index >= first_valid_dt]

    outdir = root / "artifacts"
    outdir.mkdir(parents=True, exist_ok=True)

    for name in ["EW", "MOM"]:
        run_one(name, prices_wide, features_long, cfg, outdir)

    print("Baselines complete. See artifacts/ and figures/.")

if __name__ == "__main__":
    main()
