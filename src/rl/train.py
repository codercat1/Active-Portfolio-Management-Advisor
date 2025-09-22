# src/rl/train.py
from __future__ import annotations
import argparse, json, math, os, random
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from src.utils.config import load_cfg, project_root
from src.backtest.engine import (
    WEEKS_PER_YEAR,
    load_weekly_prices,
    load_features,
    weekly_returns,
    first_week_of_month,
    portfolio_returns,
    equity_curve,
    drawdown,
    summarize_metrics,
)
from src.rl.policy import SoftmaxLinearPolicy, MLPPolicy


# ----------------------- Cap / turnover helpers -----------------------
def project_to_capped_simplex(w: pd.Series, cap: float, eps: float = 1e-12) -> pd.Series:
    """
    Project nonnegative weights onto the capped simplex:
      w_i >= 0, sum_i w_i = 1, and w_i <= cap for all i.
    """
    if cap is None or cap <= 0:
        w = w.clip(lower=0.0)
        s = float(w.sum())
        return (w / s) if s > eps else w

    w = w.clip(lower=0.0)
    s = float(w.sum())
    w = (w / s) if s > eps else w

    # Iteratively redistribute excess from capped names to uncapped names
    for _ in range(5 * max(1, len(w))):
        over = w > cap + 1e-15
        if not bool(over.any()):
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        under = ~over
        denom = float(w[under].sum())
        if denom <= eps:
            m = int((~over).sum())
            if m > 0:
                w[under] = (1.0 - cap * int(over.sum())) / float(m)
            break
        w[under] = w[under] + excess * (w[under] / denom)

    w = w / max(eps, float(w.sum()))
    w = w.clip(upper=cap)
    deficit = 1.0 - float(w.sum())
    if abs(deficit) > 1e-10:
        under = w < cap - 1e-15
        if bool(under.any()):
            w[under] = w[under] + deficit * (w[under] / max(eps, float(w[under].sum())))
        else:
            w = w / max(eps, float(w.sum()))
    return w


def enforce_turnover_cap(prev_w: pd.Series | None, curr_w: pd.Series, tcap: float) -> pd.Series:
    """
    Limit union turnover between prev_w and curr_w to tcap by linear interpolation.
    """
    EPS = 1e-12
    if prev_w is None or tcap is None or tcap <= 0:
        return curr_w
    idx = prev_w.index.union(curr_w.index)
    a = prev_w.reindex(idx).fillna(0.0)
    b = curr_w.reindex(idx).fillna(0.0)
    turn = 0.5 * (a - b).abs().sum()
    if float(turn) <= tcap + EPS:
        return b
    alpha = float(min(1.0, tcap / max(EPS, float(turn))))
    w = a + alpha * (b - a)
    w = w.clip(lower=0.0)
    s = float(w.sum())
    return (w / s) if s > EPS else w * 0.0



# ----------------------- Monthly blocks / features -----------------------
def month_blocks(rets_weekly: pd.DataFrame, rebalance_dates: pd.Index):
    blocks = []
    dates = list(rebalance_dates)
    for i in range(len(dates) - 1):
        start = dates[i]
        end = dates[i + 1]
        r_block = rets_weekly.loc[(rets_weekly.index > start) & (rets_weekly.index <= end)]
        ret_vec = (1.0 + r_block).prod() - 1.0 if len(r_block) else pd.Series(0.0, index=rets_weekly.columns)
        blocks.append((start, end, ret_vec))
    return blocks


def features_on_date(features_long: pd.DataFrame, dt) -> pd.DataFrame:
    if dt in features_long.index.get_level_values(0):
        f = features_long.loc[dt]
        return f.sort_index()
    return pd.DataFrame(columns=features_long.columns)


# ----------------------- Training epoch -----------------------
def train_epoch(policy, optimizer, blocks, features_long, cfg, device, risk_lambda: float = 0.0) -> Tuple[float, int]:
    policy.train()
    cost_bps = cfg["cost_bps"]
    cap = cfg.get("weight_cap", 0.0)
    feat_names = cfg["features"]

    total_obj = torch.zeros((), device=device)
    steps = 0

    w_prev = None
    prev_ticks = None

    # Use the first feature whose name starts with "vol" (e.g., vol_4, vol_13)
    vol_cols = [n for n in feat_names if n.lower().startswith("vol")]
    j_vol = feat_names.index(vol_cols[0]) if vol_cols else None

    for i in range(len(blocks) - 1):
        start_i, end_i, _ = blocks[i]
        _, _, ret_next_series = blocks[i + 1]

        f_df = features_on_date(features_long, start_i)
        if f_df.empty:
            continue
        f_df = f_df[feat_names]

        ret_next = ret_next_series.reindex(f_df.index).astype(float)
        mask = (~ret_next.isna()) & (~f_df.isna().any(axis=1))
        if mask.sum() < 2:
            continue

        valid_idx = mask[mask].index
        X_np = f_df.loc[valid_idx].values.astype(np.float32)
        X_np = (X_np - X_np.mean(0, keepdims=True)) / (X_np.std(0, keepdims=True) + 1e-6)
        r_np = ret_next.loc[valid_idx].values.astype(np.float32)

        X = torch.tensor(X_np, device=device)
        w = policy(X, torch.ones(X.shape[0], device=device))

        if cap and cap > 0:
            w = torch.clamp(w, max=cap)
            w = w / (w.sum() + 1e-8)

        # union-turnover vs previous month's weights
        if w_prev is None:
            turn = torch.tensor(0.0, device=device)
        else:
            valid_list = list(valid_idx)
            prev_list = list(prev_ticks or [])
            prev_map = {t: i for i, t in enumerate(prev_list)}
            curr_map = {t: i for i, t in enumerate(valid_list)}
            common = [t for t in valid_list if t in prev_map]
            if common:
                idx_c = torch.tensor([curr_map[t] for t in common], device=device)
                idx_p = torch.tensor([prev_map[t] for t in common], device=device)
                part_common = (w[idx_c] - w_prev[idx_p].to(device)).abs().sum()
            else:
                part_common = torch.tensor(0.0, device=device)
            new_only = [t for t in valid_list if t not in prev_map]
            part_new = (
                w[torch.tensor([curr_map[t] for t in new_only], device=device)].abs().sum()
                if new_only else torch.tensor(0.0, device=device)
            )
            dropped_only = [t for t in prev_list if t not in curr_map]
            part_drop = (
                w_prev[torch.tensor([prev_map[t] for t in dropped_only])].abs().sum().to(device)
                if dropped_only else torch.tensor(0.0, device=device)
            )
            turn = 0.5 * (part_common + part_new + part_drop)

        cost = turn * (cost_bps / 1e4)
        r_next_t = torch.tensor(r_np, device=device)
        reward = (w * r_next_t).sum() - cost

        if (risk_lambda > 0.0) and (j_vol is not None) and (j_vol < X.shape[1]):
            vol_factor = X[:, j_vol]
            reward = reward - risk_lambda * (w * vol_factor).sum()

        total_obj = total_obj - reward
        steps += 1
        w_prev = w.detach()
        prev_ticks = list(valid_idx)

    if steps > 0:
        optimizer.zero_grad()
        total_obj.backward()
        optimizer.step()

    return float(-total_obj.detach().cpu().item()), steps


# ----------------------- Build monthly/weekly weights -----------------------
def build_monthly_weights(policy, blocks, features_long, cfg, device) -> pd.DataFrame:
    import torch
    feat_names = cfg["features"]
    cap = float(cfg.get("weight_cap", 0.0) or 0.0)
    tcap = float(cfg.get("turnover_cap", 0.0) or 0.0)

    dates, rows = [], []
    prev_w: pd.Series | None = None

    for i in range(len(blocks) - 1):
        start_i, end_i, _ = blocks[i]
        _, _, ret_next_series = blocks[i + 1]

        # Feature snapshot for this rebalance date
        f_df = features_on_date(features_long, start_i)
        if f_df.empty:
            if prev_w is not None:
                dates.append(start_i); rows.append(prev_w)
            continue
        f_df = f_df[feat_names]

        # Mask names with valid next-month return & complete features
        ret_next = ret_next_series.reindex(f_df.index).astype(float)
        mask = (~ret_next.isna()) & (~f_df.isna().any(axis=1))
        if mask.sum() < 2:
            if prev_w is not None:
                dates.append(start_i); rows.append(prev_w)
            continue

        # Standardize features and score with the policy
        X_np = f_df.loc[mask].values.astype(np.float32)
        X_np = (X_np - X_np.mean(0, keepdims=True)) / (X_np.std(0, keepdims=True) + 1e-6)
        X = torch.tensor(X_np, device=device)

        w = policy(X, torch.ones(X.shape[0], device=device))
        w = w.detach().cpu().numpy().ravel()
        w_series = pd.Series(w, index=f_df.index[mask], dtype=float)

        # Project proposal (current valid set) to capped simplex
        w_series = project_to_capped_simplex(w_series, cap)

        # Build union with previous names (so turnover is computed correctly)
        all_names = (prev_w.index.union(w_series.index)) if prev_w is not None else w_series.index
        w_full = pd.Series(0.0, index=all_names, dtype=float)
        w_full.loc[w_series.index] = w_series.values

        # Carry weights for dropped names before turnover enforcement
        if prev_w is not None:
            dropped = prev_w.index.difference(w_series.index)
            if len(dropped):
                w_full.loc[dropped] = prev_w.loc[dropped].values

        # Enforce turnover vs previous union portfolio, then re-project
        if tcap > 0 and prev_w is not None:
            w_full = enforce_turnover_cap(prev_w, w_full, tcap)
        w_full = project_to_capped_simplex(w_full, cap)

        # Stable shape for downstream: include all tickers seen at this date
        out_idx = f_df.index.union(w_full.index)
        w_full = w_full.reindex(out_idx).fillna(0.0)

        dates.append(start_i)
        rows.append(w_full)
        prev_w = w_full

    return pd.DataFrame(rows, index=dates).sort_index()


def monthly_to_weekly(weights_monthly: pd.DataFrame, weekly_index: pd.DatetimeIndex) -> pd.DataFrame:
    w = weights_monthly.copy()
    w = w.reindex(weekly_index)
    w = w.ffill().fillna(0.0)
    return w


def summarize_window(eq_series: pd.Series, cost_series: pd.Series, start: str, end: str):
    seg = eq_series.loc[(eq_series.index >= start) & (eq_series.index <= end)]
    if seg.empty:
        return {"ann_return": 0.0, "sharpe": 0.0, "max_dd": 0.0, "cost_drag": 0.0}
    r = seg.pct_change().fillna(0.0)
    years = len(r) / WEEKS_PER_YEAR
    ann = ((1 + r).prod()) ** (1 / years) - 1 if years > 0 else 0.0
    sd = float(r.std(ddof=0))
    sh = (float(r.mean()) / sd) * math.sqrt(WEEKS_PER_YEAR) if sd > 0 else 0.0
    dd = float((seg / seg.cummax() - 1).min())
    cost_ann = float(cost_series.loc[seg.index].sum()) / max(1e-9, years)
    return {"ann_return": ann, "sharpe": sh, "max_dd": dd, "cost_drag": cost_ann}


# ----------------------- Curve logging -----------------------
def append_curve_row(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if csv_path.exists():
        df.to_csv(csv_path, mode="a", index=False, header=False)
    else:
        df.to_csv(csv_path, index=False)


# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--policy", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--hidden", type=int, nargs="*", default=[])
    ap.add_argument("--train_cutoff", default="2020-12-31")
    ap.add_argument("--init_tau", type=float, default=2.0)
    ap.add_argument("--risk_lambda", type=float, default=0.0)

    # generalization curve
    ap.add_argument("--log_curve", type=int, default=1, help="Log train/val metrics over epochs")
    ap.add_argument("--eval_every", type=int, default=5, help="Evaluation interval (epochs)")
    ap.add_argument("--curve_tag", default=None, help="CSV/figure tag; defaults to policy/tau/lam")

    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    root = project_root()

    # seeds
    seed = int(cfg.get("seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # data
    prices_wide = load_weekly_prices(root / cfg["proc_prices_path"])
    features_long = load_features(root / cfg["features_path"])
    rets_weekly = weekly_returns(prices_wide)
    rebalance_dates = first_week_of_month(prices_wide.index)
    blocks = month_blocks(rets_weekly, rebalance_dates)

    # split (train_start ≤ block ≤ cutoff)
    cutoff = pd.Timestamp(args.train_cutoff)
    train_start_ts = pd.to_datetime(cfg["train_start"])
    train_blocks = [b for b in blocks if (b[0] >= train_start_ts and b[1] <= cutoff)]
    print(f"[train] months used: {len(train_blocks)}  window: {train_start_ts.date()} -> {cutoff.date()}")

    # policy
    n_features = len(cfg["features"])
    device = torch.device(args.device)
    if args.policy == "mlp":
        policy = MLPPolicy(n_features=n_features, hidden=args.hidden or [32], init_tau=args.init_tau).to(device)
    else:
        policy = SoftmaxLinearPolicy(n_features=n_features, init_tau=args.init_tau).to(device)
    opt = optim.Adam(policy.parameters(), lr=args.lr)

    # curve file
    tag = args.curve_tag or f"{args.policy}_tau{str(args.init_tau).replace('.','p')}_lam{str(args.risk_lambda).replace('.','p')}"
    curve_csv = root / "artifacts" / "curves" / f"{tag}.csv"
    if curve_csv.exists():
        curve_csv.unlink()

    # training loop
    for ep in range(1, args.epochs + 1):
        J, n = train_epoch(policy, opt, train_blocks, features_long, cfg, device, risk_lambda=args.risk_lambda)
        print(f"Epoch {ep:3d}: objective={J:.6f} steps={n}")

        # evaluate & log curve
        if args.log_curve and (ep % args.eval_every == 0 or ep == 1 or ep == args.epochs):
            weights_m = build_monthly_weights(policy, blocks, features_long, cfg, device)
            weights_w = monthly_to_weekly(weights_m, prices_wide.index)
            port_ret_net, cost, _ = portfolio_returns(rets_weekly, weights_w, rebalance_dates, cfg["cost_bps"])
            eq = equity_curve(port_ret_net)

            tr0, tr1 = cfg["train_start"], cfg["train_end"]
            va0, va1 = cfg["val_start"], cfg["val_end"]
            S_tr = summarize_window(eq, cost, tr0, tr1)
            S_va = summarize_window(eq, cost, va0, va1)

            row = {
                "epoch": ep,
                "train_sharpe": S_tr["sharpe"],
                "val_sharpe": S_va["sharpe"],
                "train_ann": S_tr["ann_return"],
                "val_ann": S_va["ann_return"],
                "train_maxdd": S_tr["max_dd"],
                "val_maxdd": S_va["max_dd"],
                "train_obj": J,
            }
            append_curve_row(curve_csv, row)

    # final rollout on FULL blocks
    weights_m = build_monthly_weights(policy, blocks, features_long, cfg, device)
    weights_w = monthly_to_weekly(weights_m, prices_wide.index)

    port_ret_net, cost, turnover = portfolio_returns(rets_weekly, weights_w, rebalance_dates, cfg["cost_bps"])
    eq = equity_curve(port_ret_net)
    dd = drawdown(eq)
    summary = summarize_metrics(port_ret_net, cost, turnover)

    # save artifacts (plus split metrics)
    tr0, tr1 = cfg["train_start"], cfg["train_end"]
    va0, va1 = cfg["val_start"], cfg["val_end"]
    te0, te1 = cfg["test_start"], cfg["test_end"]
    split_summary = {
        "train": summarize_window(eq, cost, tr0, tr1),
        "val": summarize_window(eq, cost, va0, va1),
        "test": summarize_window(eq, cost, te0, te1),
    }

    outdir = root / "artifacts"
    outdir.mkdir(parents=True, exist_ok=True)
    (weights_w.stack().rename("weight").reset_index()
        .to_csv(outdir / "weights_rl_policy.csv", index=False))
    eq_path = outdir / "equity_rl_policy.csv"
    pd.DataFrame({
        "date": eq.index,
        "equity": eq.values,
        "cost": cost.reindex(eq.index).fillna(0.0).values,
    }).to_csv(eq_path, index=False)

    with open(outdir / "metrics_rl_policy.json", "w") as f:
        json.dump({
            "equity_curve_csv": str(eq_path).replace("\\", "/"),
            "summary": summary,
            "splits": split_summary
        }, f, indent=2)

    from src.backtest.plots import plot_equity
    fig_path = Path("figures") / "rl_equity.png"
    plot_equity(eq, dd, fig_path, "RL Policy — Equity & Drawdown")

    # --- save checkpoint for inference-only rollouts (tools/infer_latest.py) ---
    ckpt = outdir / ("policy_mlp.pt" if args.policy == "mlp" else "policy_linear.pt")
    torch.save(policy.state_dict(), ckpt)
    print("Saved model checkpoint:", ckpt)

    print("RL training complete. See artifacts/ and figures/.")


if __name__ == "__main__":
    main()
