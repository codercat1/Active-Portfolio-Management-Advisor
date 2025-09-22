import argparse
from pathlib import Path
import pandas as pd

from src.utils.config import load_cfg

def union_turn(a: pd.Series, b: pd.Series) -> float:
    idx = a.index.union(b.index)
    A = a.reindex(idx).fillna(0.0)
    B = b.reindex(idx).fillna(0.0)
    return 0.5 * (A - B).abs().sum()

def main():
    ap = argparse.ArgumentParser(description="Validate cap/turnover on a weights CSV.")
    ap.add_argument("--cfg", default="config/project.yaml", help="Path to project YAML.")
    ap.add_argument("--weights", default="artifacts/weights_rl_policy.csv",
                    help="Path to weights CSV to validate.")
    ap.add_argument("--cap", type=float, default=None,
                    help="Override per-name cap; if not set, read from cfg.")
    ap.add_argument("--tcap", type=float, default=None,
                    help="Override turnover cap; if not set, read from cfg.")
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    CAP  = args.cap  if args.cap  is not None else float(cfg.get("weight_cap", 0.10))
    TCAP = args.tcap if args.tcap is not None else float(cfg.get("turnover_cap", 0.10))

    w = pd.read_csv(args.weights, parse_dates=["date"])
    w_p = w.pivot(index="date", columns="ticker", values="weight").sort_index()

    last_dt = w_p.index[-1]
    v = w_p.loc[last_dt].fillna(0.0)

    print("Config:", args.cfg)
    print("Weights file:", Path(args.weights).resolve())
    print("Caps -> per-name:", CAP, "  turnover:", TCAP)
    print("\nLast rebalance:", last_dt.date())
    print("Sum of weights:", float(v.sum()))
    print("Max weight:", float(v.max()))
    viol = v[v > CAP + 1e-12]
    print("Names over cap:", list(viol.index) if len(viol) else "None")

    print("\nTop 15 weights:")
    print((v.sort_values(ascending=False).head(15) * 100).round(2))

    print("\nRecent union turnover (last ~6):")
    for dt_prev, dt_curr in zip(w_p.index[-7:-1], w_p.index[-6:]):
        t = union_turn(w_p.loc[dt_prev].fillna(0.0), w_p.loc[dt_curr].fillna(0.0))
        status = "OK" if t <= TCAP + 1e-12 else "OVER"
        print(f"{dt_prev.date()} → {dt_curr.date()}  turnover={t:.4f}  {status}")

if __name__ == "__main__":
    main()
