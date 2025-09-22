# tools/infer_latest.py
from __future__ import annotations
import argparse, json, sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.utils.config import load_cfg, project_root
from src.backtest.engine import (
    load_weekly_prices, load_features, weekly_returns, first_week_of_month,
    portfolio_returns, equity_curve, drawdown, summarize_metrics
)
from src.rl.policy import SoftmaxLinearPolicy, MLPPolicy
from src.rl.train import month_blocks, build_monthly_weights, monthly_to_weekly

def main():
    ap = argparse.ArgumentParser(description="Fast inference-only rollout (no retraining).")
    ap.add_argument("--cfg", default="config/project.yaml")
    ap.add_argument("--policy", choices=["linear","mlp"], default="linear")
    ap.add_argument("--hidden", type=int, nargs="*", default=[], help="MLP hidden sizes (must match training).")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model_path", default=None, help="Override path to saved policy .pt")
    ap.add_argument("--make_ship", default="ship_live", help="Optional: copy outputs into artifacts/<folder>")
    ap.add_argument("--explain", action="store_true", help="Run tools.export_reasons on the produced weights.")
    args = ap.parse_args()

    cfg  = load_cfg(args.cfg)
    root = project_root()

    # --- load data ---
    prices_wide   = load_weekly_prices(root / cfg["proc_prices_path"])
    features_long = pd.read_parquet(root / cfg["features_path"])  # (date,ticker) long

    rets_weekly   = weekly_returns(prices_wide)
    rebal_dates   = first_week_of_month(prices_wide.index)
    blocks        = month_blocks(rets_weekly, rebal_dates)

    # --- create policy & load saved weights ---
    n_features = len(cfg["features"])
    device = torch.device(args.device)

    if args.policy == "mlp":
        policy = MLPPolicy(n_features=n_features, hidden=args.hidden or [32], init_tau=1.0).to(device)
        default_model = root / "artifacts" / "policy_mlp.pt"
    else:
        policy = SoftmaxLinearPolicy(n_features=n_features, init_tau=1.0).to(device)
        default_model = root / "artifacts" / "policy_linear.pt"

    model_path = Path(args.model_path) if args.model_path else default_model
    if not model_path.exists():
        raise SystemExit(f"Saved model not found: {model_path} (did you add the save patch and run training?)")

    state = torch.load(model_path, map_location=device)
    policy.load_state_dict(state)
    policy.eval()

    # --- rollout monthly -> weekly weights with current data ---
    weights_m = build_monthly_weights(policy, blocks, features_long, cfg, device)
    weights_w = monthly_to_weekly(weights_m, prices_wide.index)

    # --- simulate PnL (net of costs) ---
    port_ret_net, cost, turnover = portfolio_returns(rets_weekly, weights_w, rebal_dates, cfg["cost_bps"])
    eq = equity_curve(port_ret_net)
    dd = drawdown(eq)
    summary = summarize_metrics(port_ret_net, cost, turnover)

    # --- write outputs (live) ---
    art = root / "artifacts"
    art.mkdir(parents=True, exist_ok=True)

    w_path = art / "weights_rl_live.csv"
    e_path = art / "equity_rl_live.csv"
    m_path = art / "metrics_rl_live.json"

    (weights_w.stack().rename("weight").reset_index()
        .to_csv(w_path, index=False))
    eq_df = pd.DataFrame({
        "date": eq.index, "equity": eq.values,
        "cost": cost.reindex(eq.index).fillna(0.0).values
    })
    eq_df.to_csv(e_path, index=False)

    with open(m_path, "w") as f:
        json.dump({
            "equity_curve_csv": str(e_path).replace("\\","/"),
            "summary": summary
        }, f, indent=2)

    print("Saved:", w_path)
    print("Saved:", e_path)
    print("Saved:", m_path)

    # --- optional: export reasons + make a mini ship folder the app can pick up ---
    if args.explain:
        # run reasons against the *live* weights we just wrote
        subprocess.check_call([
            sys.executable, "-m", "tools.export_reasons",
            "--weights", str(w_path), "--out", str(art / "reasons_rl_live.csv")
        ], cwd=root)
        print("Saved:", art / "reasons_rl_live.csv")

    if args.make_ship:
        ship = art / args.make_ship
        ship.mkdir(parents=True, exist_ok=True)

        # copy RL live as a self-contained “frozen” folder
        (ship / "equity_rl_policy.csv").write_bytes(e_path.read_bytes())
        (ship / "weights_rl_policy.csv").write_bytes(w_path.read_bytes())
        (ship / "metrics_rl_policy.json").write_bytes(m_path.read_bytes())

        # reasons if present
        r_live = art / "reasons_rl_live.csv"
        if r_live.exists():
            (ship / "reasons_rl_policy.csv").write_bytes(r_live.read_bytes())

        # baselines if present (optional)
        for f in ["equity_baseline_EW.csv", "equity_baseline_MOM.csv"]:
            src = art / f
            if src.exists():
                (ship / f).write_bytes(src.read_bytes())

        # config snapshot
        (ship / "project_frozen.yaml").write_bytes((root / "config" / "project.yaml").read_bytes())
        print("Ship folder ready:", ship)

if __name__ == "__main__":
    main()
