# tools/evaluate_final.py
from __future__ import annotations
import math, os
from pathlib import Path
from dataclasses import dataclass
import sys

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional: HAC/Newey-West test (skip if not installed)
try:
    import statsmodels.api as sm
    HAVE_SM = True
except Exception:
    HAVE_SM = False

# ---- Project helpers (reuse config + root) ----
from src.utils.config import load_cfg, project_root

@dataclass
class EvalPaths:
    root: Path
    art: Path
    out: Path

def paths() -> EvalPaths:
    root = project_root()
    art  = root / "artifacts"
    out  = art / "eval"
    out.mkdir(parents=True, exist_ok=True)
    return EvalPaths(root, art, out)

# ---- IO ----
def load_equity_csv(p: Path) -> pd.DataFrame:
    if not p.exists():
        raise FileNotFoundError(f"Missing equity CSV: {p}")
    df = pd.read_csv(p, parse_dates=["date"]).sort_values("date")
    if "equity" not in df.columns:
        raise ValueError(f"'equity' column not found in {p}")
    if "cost" not in df.columns:
        # allow older files; set zero cost if absent
        df["cost"] = 0.0
    return df

def window(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["date"] >= start) & (df["date"] <= end)].copy()

# ---- Weekly metrics (aligned with your backtest engine) ----
W = 52.0

def weekly_metrics(eq_df: pd.DataFrame) -> dict:
    eq = eq_df.set_index("date")["equity"].astype(float)
    r  = eq.pct_change().fillna(0.0)
    years = len(r)/W if len(r) else 0.0
    ann = ((1+r).prod())**(1/years) - 1 if years>0 else 0.0
    sd  = float(r.std(ddof=0))
    sharpe = (float(r.mean())/sd)*math.sqrt(W) if sd>0 else 0.0
    mdd = float((eq/eq.cummax() - 1.0).min()) if len(eq)>0 else 0.0
    cost_drag = float(eq_df["cost"].sum()) / max(1e-9, years) if years>0 else 0.0
    return {"AnnReturn": ann, "Sharpe": sharpe, "MaxDD": mdd, "CostDrag": cost_drag}

# ---- Monthly series for tables & HAC tests ----
def to_monthly_returns(eq_df: pd.DataFrame) -> pd.Series:
    """Resample weekly equity to month-end equity -> monthly returns."""
    eq = eq_df.set_index("date")["equity"].asfreq("W-FRI").ffill()
    meq = eq.resample("M").last().dropna()
    mret = meq.pct_change().dropna()
    return mret

def hac_test(diff: pd.Series, maxlags: int = 3) -> tuple[float, float]:
    """HAC/Newey-West mean-difference test of RL minus baseline monthly returns."""
    if not HAVE_SM:
        return float("nan"), float("nan")
    y = diff.dropna().values
    X = np.ones((len(y), 1))
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return float(res.tvalues[0]), float(res.pvalues[0])

# ---- Plots ----
def plot_equity(curves: dict[str, pd.Series], out_path: Path, title: str):
    ax = None
    for name, s in curves.items():
        s.plot(ax=ax, label=name)
        ax = plt.gca()
    ax.set_title(title)
    ax.set_ylabel("Equity")
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()

def plot_drawdown(curves: dict[str, pd.Series], out_path: Path, title: str):
    ax = None
    for name, s in curves.items():
        dd = (s / s.cummax() - 1.0)
        dd.plot(ax=ax, label=name)
        ax = plt.gca()
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()

def plot_rolling_sharpe_weekly(eq_dict: dict[str, pd.DataFrame], out_path: Path, win: int = 26):
    ax = None
    for name, df in eq_dict.items():
        eq = df.set_index("date")["equity"].astype(float)
        r  = eq.pct_change().fillna(0.0)
        # weekly rolling sharpe
        rs = (r.rolling(win).mean() / (r.rolling(win).std(ddof=0) + 1e-12)) * math.sqrt(W)
        rs.plot(ax=ax, label=name)
        ax = plt.gca()
    ax.set_title(f"Rolling Sharpe ({win} weeks)")
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()

# ---- Main evaluation ----
def main():
    P = paths()
    cfg = load_cfg(str(P.root / "config" / "project.yaml"))

    # Test window from your config (hard default if missing)
    TEST_START = cfg.get("test_start", "2021-01-01")
    TEST_END   = cfg.get("test_end",   "2024-12-31")

    # Load artifacts
    f_rl  = P.art / "equity_rl_policy.csv"
    f_ew  = P.art / "equity_baseline_EW.csv"
    f_mom = P.art / "equity_baseline_MOM.csv"

    RL   = load_equity_csv(f_rl)
    EW   = load_equity_csv(f_ew)   if f_ew.exists()  else None
    MOM  = load_equity_csv(f_mom)  if f_mom.exists() else None

    # Slice to test window
    RLw  = window(RL,  TEST_START, TEST_END)
    EWw  = window(EW,  TEST_START, TEST_END) if EW is not None else None
    MOMw = window(MOM, TEST_START, TEST_END) if MOM is not None else None

    # Weekly metrics table
    rows = [("RL (Softmax)", weekly_metrics(RLw))]
    if EWw is not None:  rows.append(("Equal Weight", weekly_metrics(EWw)))
    if MOMw is not None: rows.append(("Momentum 6m", weekly_metrics(MOMw)))

    summary = pd.DataFrame({name: m for name, m in rows}).T
    summary = summary[["AnnReturn","Sharpe","MaxDD","CostDrag"]]
    summary.to_csv(P.out / "summary_test_window.csv")
    print("\n== Test-window metrics (weekly) ==")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    # Equity & drawdown plots
    curves = {"RL (Softmax)": RLw.set_index("date")["equity"].astype(float)}
    if EWw is not None:
        curves["Equal Weight"] = EWw.set_index("date")["equity"].astype(float)
    if MOMw is not None:
        curves["Momentum 6m"] = MOMw.set_index("date")["equity"].astype(float)

    plot_equity(curves, P.out / "equity_test_window.png",
                f"Equity (after-cost) — {TEST_START} to {TEST_END}")
    plot_drawdown(curves, P.out / "drawdown_test_window.png",
                  f"Drawdown — {TEST_START} to {TEST_END}")

    # Rolling weekly Sharpe (26w window)
    eq_map = {"RL (Softmax)": RLw}
    if EWw is not None:  eq_map["Equal Weight"] = EWw
    if MOMw is not None: eq_map["Momentum 6m"] = MOMw
    plot_rolling_sharpe_weekly(eq_map, P.out / "rolling_sharpe_26w.png", win=26)

    # Monthly series & HAC tests (RL vs baselines)
    RLm = to_monthly_returns(RLw)
    lines = []
    if EWw is not None:
        EWm = to_monthly_returns(EWw)
        diff = RLm.align(EWm, join="inner")[0] - EWm.align(RLm, join="inner")[0]
        t,p = hac_test(diff, maxlags=3)
        lines.append(f"RL - EW:  t={t:.3f}  p={p:.4f}" if HAVE_SM else "RL - EW: (statsmodels not installed)")
    if MOMw is not None:
        MOMm = to_monthly_returns(MOMw)
        diff = RLm.align(MOMm, join="inner")[0] - MOMm.align(RLm, join="inner")[0]
        t,p = hac_test(diff, maxlags=3)
        lines.append(f"RL - MOM: t={t:.3f}  p={p:.4f}" if HAVE_SM else "RL - MOM: (statsmodels not installed)")

    if lines:
        (P.out / "hac_tests.txt").write_text("\n".join(lines))
        print("\n== HAC tests (monthly mean diff, maxlags=3) ==")
        print("\n".join(lines))
    else:
        print("\n(No baselines present for HAC tests.)")

    print(f"\nSaved outputs under: {P.out.resolve()}")

if __name__ == "__main__":
    main()
