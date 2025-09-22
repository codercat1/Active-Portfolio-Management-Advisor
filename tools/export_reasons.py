# tools/export_reasons.py
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.utils.config import load_cfg, project_root
from src.backtest.engine import load_weekly_prices, load_features, first_week_of_month

PREFS = {
    "ret_26": ("6m momentum", +1),
    "ret_52": ("12m momentum", +1),   
    "ret_4":  ("1m momentum", +1),
    "vol_13": ("3m volatility", -1),  
    "vol_4":  ("volatility",  -1),
    "dd_1y":  ("1y drawdown", -1),
}

def mk_reason(z, name, prefer_dir, hi=+1.0, lo=-1.0):
    """
    Turn a z-score into a human phrase respecting preference direction.
    prefer_dir = +1  -> high is good
    prefer_dir = -1  -> low is good
    """
    if np.isnan(z):
        return None
    # high/low relative to the cross-section
    if z >= hi:
        if prefer_dir > 0:
            return f"strong {name} (+{z:.1f}σ)"
        else:
            return f"high {name} (+{z:.1f}σ)"  # explicitly a negative signpost
    if z <= lo:
        if prefer_dir > 0:
            return f"weak {name} ({z:.1f}σ)"
        else:
            # low is desirable when prefer_dir < 0
            prefix = "low" if name == "volatility" else "shallow"
            return f"{prefix} {name} ({z:.1f}σ)"
    return None

def format_reason_row(zrow: pd.Series):
    notes = []
    for feat, (nice, d) in PREFS.items():
        if feat in zrow:
            r = mk_reason(float(zrow[feat]), nice, d)
            if r: notes.append(r)
    return "; ".join(notes) if notes else "balanced signals"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="artifacts/weights_rl_policy.csv",
                    help="Path to RL weights CSV (use variant path for frozen runs).")
    ap.add_argument("--out", default="artifacts/reasons_rl_policy.csv",
                    help="Where to write the reasons CSV.")
    ap.add_argument("--topk", type=int, default=15, help="Top names per rebalance to explain.")
    args = ap.parse_args()

    cfg  = load_cfg("config/project.yaml")
    root = project_root()

    # data & features
    prices   = load_weekly_prices(root / cfg["proc_prices_path"])
    feats    = load_features(root / cfg["features_path"])  # index=(date,ticker)
    rebal    = first_week_of_month(prices.index)

    # weights to explain
    w_path = root / args.weights
    if not w_path.exists():
        raise FileNotFoundError(f"weights file not found: {w_path}")
    w = pd.read_csv(w_path)
    w = w.pivot(index="date", columns="ticker", values="weight")
    w.index = pd.to_datetime(w.index)

    # optional cap from config
    cap = float(cfg.get("weight_cap", 0.0)) or None

    rows = []
    prev_weights = None
    for dt in rebal:
        if dt not in w.index: 
            continue
        # features snapshot
        if dt not in feats.index.get_level_values(0):
            continue

        F = feats.loc[dt]  # (tickers x features)
        cols = [c for c in PREFS.keys() if c in F.columns]
        if not cols:
            continue

        # z-score by cross-section (per feature)
        Z = (F[cols] - F[cols].mean()) / (F[cols].std(ddof=0) + 1e-9)

        w_dt = w.loc[dt].dropna().sort_values(ascending=False)
        top  = w_dt.head(args.topk)

        for tic, wt in top.items():
            zrow = Z.loc[tic] if tic in Z.index else pd.Series(dtype=float)
            reason = format_reason_row(zrow)

            prev_wt = np.nan
            if prev_weights is not None and tic in prev_weights.index:
                prev_wt = float(prev_weights.loc[tic])

            rows.append({
                "date": dt,
                "ticker": tic,
                "weight": float(wt),
                "weight_pct": float(wt)*100.0,
                "delta_weight_pct": (float(wt) - prev_wt)*100.0 if not np.isnan(prev_wt) else np.nan,

                # z-scores (write only if present; else NaN)
                "ret_4_z":    float(zrow.get("ret_4",    np.nan)),
                "ret_26_z":   float(zrow.get("ret_26",   np.nan)),
                "ret_52_z":   float(zrow.get("ret_52",   np.nan)),   
                "vol_4_z":    float(zrow.get("vol_4",    np.nan)),
                "vol_13_z":   float(zrow.get("vol_13",   np.nan)),
                "dd_1y_z":    float(zrow.get("dd_1y",    np.nan)),

                "cap_hit":   (cap is not None and float(wt) >= cap - 1e-6),
                "reason": reason
            })

        prev_weights = w_dt  # for delta next month

    out = pd.DataFrame(rows).sort_values(["date","weight"], ascending=[True,False])
    out_path = root / args.out
    out.to_csv(out_path, index=False)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
