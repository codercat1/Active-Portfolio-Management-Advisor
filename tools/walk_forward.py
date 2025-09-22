# tools/walk_forward.py
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import pandas as pd
import numpy as np
import subprocess

from src.utils.config import load_cfg, project_root
from src.backtest.engine import (
    load_weekly_prices, first_week_of_month, equity_curve, drawdown,
    WEEKS_PER_YEAR,
)

ROOT = project_root()
ART  = ROOT / "artifacts"
FIGS = ROOT / "figures"

def next_rebalance_after(rebal_dates: pd.Index, cutoff_ts: pd.Timestamp) -> pd.Timestamp | None:
    later = rebal_dates[rebal_dates > cutoff_ts]
    return later.min() if len(later) else None

def metrics_from_seg(eq_seg: pd.Series, cost_seg: pd.Series):
    r = eq_seg.pct_change().fillna(0.0)
    years = len(r)/WEEKS_PER_YEAR if len(r) else 0.0
    ann = ((1+r).prod())**(1/years) - 1 if years > 0 else 0.0
    sd  = float(r.std(ddof=0))
    sh  = (float(r.mean())/sd)*math.sqrt(WEEKS_PER_YEAR) if sd > 0 else 0.0
    maxdd = float((eq_seg/eq_seg.cummax() - 1).min()) if len(eq_seg) else 0.0
    cost_annual = float(cost_seg.sum()) / max(1e-9, years)
    return {"ann_return":ann, "sharpe":sh, "max_dd":maxdd, "cost_drag":cost_annual}

def run_train_once(args, cutoff_iso: str, tag: str):
    cmd = [
        sys.executable, "-m", "src.rl.train",
        "--cfg", args.cfg,
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--train_cutoff", cutoff_iso,
        "--init_tau", str(args.init_tau),
        "--risk_lambda", str(args.risk_lambda),
        "--device", args.device,
        "--log_curve", "0",  # keep training silent here
    ]
    print(">>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)
    # artifacts written to artifacts/equity_rl_policy.csv etc.

def main():
    ap = argparse.ArgumentParser(description="Walk-forward OOS evaluation by re-training at successive cutoffs.")
    ap.add_argument("--cfg", default="config/project.yaml")
    ap.add_argument("--start_cutoff", default=None, help="YYYY-MM-DD; default=val_end from cfg")
    ap.add_argument("--end_cutoff",   default=None, help="YYYY-MM-DD; last training cutoff; default=test_end from cfg minus oos_months")
    ap.add_argument("--step_months",  type=int, default=12, help="Months between successive retrains")
    ap.add_argument("--oos_months",   type=int, default=12, help="OOS window length after each cutoff")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr",     type=float, default=0.02)
    ap.add_argument("--init_tau", type=float, default=1.2)
    ap.add_argument("--risk_lambda", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg  = load_cfg(args.cfg)
    root = project_root()

    # Build schedule
    prices_wide = load_weekly_prices(root / cfg["proc_prices_path"])
    rebal_dates = first_week_of_month(prices_wide.index)

    val_end  = pd.to_datetime(cfg["val_end"])
    test_end = pd.to_datetime(cfg["test_end"])

    start_cutoff = pd.to_datetime(args.start_cutoff) if args.start_cutoff else val_end
    # ensure last cutoff leaves room for OOS window
    end_cutoff_default = (test_end - pd.DateOffset(months=args.oos_months))
    end_cutoff = pd.to_datetime(args.end_cutoff) if args.end_cutoff else end_cutoff_default

    # Generate yearly (or step_months) cutoffs
    cutoffs = []
    cur = start_cutoff
    while cur <= end_cutoff:
        cutoffs.append(cur.normalize())
        cur = cur + pd.DateOffset(months=args.step_months)

    if not cutoffs:
        print("No cutoffs produced. Check dates/params.")
        return

    # Storage for stitched OOS
    all_rows = []
    fold_summaries = []

    for k, cutoff_ts in enumerate(cutoffs, 1):
        cutoff_iso = cutoff_ts.strftime("%Y-%m-%d")
        oos_start = next_rebalance_after(rebal_dates, cutoff_ts)
        if oos_start is None:
            print(f"[{cutoff_iso}] No rebalance after cutoff; stopping.")
            break
        oos_end = oos_start + pd.DateOffset(months=args.oos_months)

        tag = f"wf_cutoff_{cutoff_ts.date()}"
        print(f"\n=== Fold {k}: train ≤ {cutoff_iso} | OOS: {oos_start.date()} → {oos_end.date()} ===")
        run_train_once(args, cutoff_iso, tag)

        # Load the just-written equity & cost
        eq_df = pd.read_csv(ART / "equity_rl_policy.csv", parse_dates=["date"])
        eq_df = eq_df[(eq_df["date"] >= oos_start) & (eq_df["date"] <= oos_end)]
        if eq_df.empty:
            print(f"[{tag}] OOS segment empty; continuing.")
            continue

        # Metrics for this segment
        eq_seg = eq_df.set_index("date")["equity"].astype(float)
        cost_seg = eq_df.set_index("date")["cost"].astype(float) if "cost" in eq_df.columns else pd.Series(0.0, index=eq_seg.index)
        ms = metrics_from_seg(eq_seg, cost_seg)
        print(f"  OOS Sharpe={ms['sharpe']:.2f}  Ann={ms['ann_return']:.2%}  MaxDD={ms['max_dd']:.2%}  CostDrag={ms['cost_drag']:.4f}")
        fold_summaries.append({"cutoff": cutoff_iso, "oos_start": str(oos_start.date()), "oos_end": str(oos_end.date()), **ms})

        # Keep weekly returns for stitching
        r = eq_seg.pct_change().fillna(0.0)
        seg = pd.DataFrame({"date": r.index, "ret": r.values, "cost": cost_seg.reindex(r.index).fillna(0.0).values})
        all_rows.append(seg)

    if not all_rows:
        print("No OOS segments collected.")
        return

    oos_all = pd.concat(all_rows, axis=0, ignore_index=True).drop_duplicates(subset=["date"]).sort_values("date")
    oos_all["equity"] = (1.0 + oos_all["ret"]).cumprod()

    outdir = ART / "walk_forward"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "wf_oos_weekly.csv").write_text(oos_all.to_csv(index=False))
    print("Saved:", (outdir / "wf_oos_weekly.csv"))

    # Aggregate metrics
    eq_all = oos_all.set_index("date")["equity"]
    cost_all = oos_all.set_index("date")["cost"]
    agg = metrics_from_seg(eq_all, cost_all)

    payload = {
        "params": {
            "step_months": args.step_months,
            "oos_months": args.oos_months,
            "epochs": args.epochs,
            "lr": args.lr,
            "init_tau": args.init_tau,
            "risk_lambda": args.risk_lambda,
        },
        "folds": fold_summaries,
        "aggregate_oos": agg,
    }
    with open(outdir / "wf_summary.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("Saved:", (outdir / "wf_summary.json"))

    # Optional plot
    try:
        import matplotlib.pyplot as plt
        FIGS.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(7.5,4.5))
        eq_all.plot()
        plt.title("Walk-forward OOS equity (stitched)")
        plt.ylabel("Equity")
        plt.tight_layout()
        out_fig = FIGS / "walk_forward_oos.png"
        plt.savefig(out_fig, dpi=140)
        print("Saved:", out_fig)
    except Exception as e:
        print("Plot failed:", e)

if __name__ == "__main__":
    main()
