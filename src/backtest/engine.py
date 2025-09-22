# src/backtest/engine.py
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional

WEEKS_PER_YEAR = 52.0


# -----------------------------
# I/O helpers
# -----------------------------
def load_weekly_prices(proc_prices_path: Path) -> pd.DataFrame:
    long = pd.read_parquet(proc_prices_path)
    wide = long["Adj Close"].unstack("ticker").sort_index()
    wide = wide.dropna(how="all", axis=1)
    return wide

def load_features(features_path: Path) -> pd.DataFrame:
    f = pd.read_parquet(features_path)
    f = f.sort_index()
    return f

def weekly_returns(prices_wide: pd.DataFrame) -> pd.DataFrame:
    return prices_wide.pct_change().fillna(0.0)

def first_week_of_month(dates: pd.DatetimeIndex) -> pd.Index:
    months = dates.to_period("M")
    is_first = (months != months.shift(1))
    return dates[is_first]


# -----------------------------
# Constraints / projections
# -----------------------------
def project_to_capped_simplex_series(
    w: pd.Series, cap: float, eps: float = 1e-12
) -> pd.Series:
    """
    Project nonnegative weights onto the capped simplex:
        w_i >= 0, sum_i w_i = 1, and w_i <= cap for all i.
    """
    if cap is None or cap <= 0:
        w = w.clip(lower=0.0)
        s = float(w.sum())
        return (w / s) if s > eps else w * 0.0

    w = w.clip(lower=0.0)
    s = float(w.sum())
    w = (w / s) if s > eps else w * 0.0

    # Iteratively redistribute excess from capped names to uncapped names.
    for _ in range(5 * max(1, len(w))):
        over = w > cap + 1e-15
        if not bool(over.any()):
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        under = ~over
        denom = float(w[under].sum())
        if denom <= eps:
            # Degenerate: too many at cap, spread remainder evenly.
            m = int((~over).sum())
            if m > 0:
                w[under] = (1.0 - cap * int(over.sum())) / float(m)
            break
        w[under] = w[under] + excess * (w[under] / denom)

    # Normalize and final deficit redistribution (prevents tiny drift).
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


def enforce_turnover_cap(
    prev_w: Optional[pd.Series], curr_w: pd.Series, tcap: float, eps: float = 1e-12
) -> pd.Series:
    """
    Limit union turnover between prev_w and curr_w to tcap by linearly interpolating:
        w* = prev + alpha * (curr - prev), where alpha = min(1, tcap / turnover(prev,curr))
    """
    if prev_w is None or tcap is None or tcap <= 0:
        return curr_w

    idx = prev_w.index.union(curr_w.index)
    a = prev_w.reindex(idx).fillna(0.0)
    b = curr_w.reindex(idx).fillna(0.0)
    turn = 0.5 * (a - b).abs().sum()
    if float(turn) <= tcap + eps:
        return b

    alpha = float(min(1.0, tcap / max(eps, float(turn))))
    w = a + alpha * (b - a)
    w = w.clip(lower=0.0)
    s = float(w.sum())
    return (w / s) if s > eps else w * 0.0


# -----------------------------
# Baseline weight constructors
# -----------------------------
def build_weights_equal_weight(
    prices_wide: pd.DataFrame,
    rebalance_dates: pd.Index,
    weight_cap: float,
    turnover_cap: Optional[float] = None,   # <- optional polish: apples-to-apples with RL
) -> pd.DataFrame:
    tickers = prices_wide.columns
    weights = pd.DataFrame(index=prices_wide.index, columns=tickers, dtype=float)
    prev = None  # type: Optional[pd.Series]

    for dt in prices_wide.index:
        if dt in rebalance_dates:
            available = tickers[~prices_wide.loc[dt, tickers].isna()]
            if len(available) == 0:
                curr = prev if prev is not None else pd.Series(0.0, index=tickers)
            else:
                w = pd.Series(1.0 / len(available), index=available, dtype=float)
                w = w.reindex(tickers, fill_value=0.0)

                # Cap projection
                w = project_to_capped_simplex_series(w, weight_cap)

                # Optional turnover cap
                if turnover_cap is not None and prev is not None:
                    w = enforce_turnover_cap(prev, w, turnover_cap)
                    w = project_to_capped_simplex_series(w, weight_cap)

                curr = w
        else:
            curr = prev if prev is not None else pd.Series(0.0, index=tickers)

        weights.loc[dt] = curr
        prev = curr

    return weights


def build_weights_momentum_top_decile(
    prices_wide: pd.DataFrame,
    features_long: pd.DataFrame,
    rebalance_dates: pd.Index,
    weight_cap: float,
    feature_name: str = "ret_26",
    top_frac: float = 0.10,
    turnover_cap: Optional[float] = None,   # <- optional polish: apples-to-apples with RL
) -> pd.DataFrame:
    tickers = prices_wide.columns
    weights = pd.DataFrame(index=prices_wide.index, columns=tickers, dtype=float)
    prev = None  # type: Optional[pd.Series]

    f_wide = features_long[feature_name].unstack("ticker").reindex(prices_wide.index).dropna(how="all", axis=1)

    for dt in prices_wide.index:
        if dt in rebalance_dates:
            scores = f_wide.loc[dt].dropna()
            if len(scores) == 0:
                curr = prev if prev is not None else pd.Series(0.0, index=tickers)
            else:
                n_select = max(1, int(np.floor(len(scores) * top_frac)))
                top = scores.sort_values(ascending=False).head(n_select).index
                w = pd.Series(0.0, index=tickers, dtype=float)
                w.loc[top] = 1.0 / len(top)

                # Cap projection
                w = project_to_capped_simplex_series(w, weight_cap)

                # Optional turnover cap
                if turnover_cap is not None and prev is not None:
                    w = enforce_turnover_cap(prev, w, turnover_cap)
                    w = project_to_capped_simplex_series(w, weight_cap)

                curr = w
        else:
            curr = prev if prev is not None else pd.Series(0.0, index=tickers)

        weights.loc[dt] = curr
        prev = curr

    return weights


# -----------------------------
# Portfolio simulation & metrics
# -----------------------------
def portfolio_returns(
    rets: pd.DataFrame,
    weights_tgt: pd.DataFrame,
    rebalance_dates: pd.Index,
    cost_bps: float
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Simulate portfolio with drift between rebalances.
    Returns: (net_weekly_return, cost_series, turnover_series)
    """
    rets, weights_tgt = rets.align(weights_tgt, join="left", axis=0)
    weights_tgt = weights_tgt.ffill().fillna(0.0)

    tickers = rets.columns
    current = pd.Series(0.0, index=tickers)
    port_ret = []
    cost = []
    turnover = []

    for dt in rets.index:
        r = rets.loc[dt].fillna(0.0)

        # Return of current holdings pre-rebalance
        pr = float((current * r).sum())
        port_ret.append(pr)

        # Drift holdings
        if current.sum() != 0:
            current = current * (1.0 + r)
            s = float(current.sum())
            if s != 0:
                current = current / s

        if dt in rebalance_dates:
            tgt = weights_tgt.loc[dt].fillna(0.0)

            pre = current.copy()
            if float(pre.sum()) != 0:
                pre = pre / float(pre.sum())

            tv = 0.0 if float(pre.sum()) == 0 else 0.5 * (pre - tgt).abs().sum()
            c = float(tv) * (cost_bps / 1e4)

            cost.append(c)
            turnover.append(float(tv))

            current = tgt.copy()
        else:
            cost.append(0.0)
            turnover.append(0.0)

    port_ret = pd.Series(port_ret, index=rets.index)
    cost = pd.Series(cost, index=rets.index)
    turnover = pd.Series(turnover, index=rets.index)

    port_ret_net = port_ret - cost
    return port_ret_net, cost, turnover


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()

def drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1.0

def annualize_return(weekly_ret: pd.Series) -> float:
    growth = (1.0 + weekly_ret).prod()
    years = len(weekly_ret) / WEEKS_PER_YEAR
    return float(growth ** (1.0 / years) - 1.0) if years > 0 else 0.0

def sharpe_ratio(weekly_ret: pd.Series) -> float:
    mu = weekly_ret.mean()
    sd = weekly_ret.std(ddof=0)
    if sd == 0:
        return 0.0
    return float((mu / sd) * np.sqrt(WEEKS_PER_YEAR))

def sortino_ratio(weekly_ret: pd.Series) -> float:
    downside = weekly_ret.copy()
    downside[downside > 0] = 0.0
    dd_std = downside.std(ddof=0)
    if dd_std == 0:
        return 0.0
    mu = weekly_ret.mean()
    return float((mu / dd_std) * np.sqrt(WEEKS_PER_YEAR))

def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown(equity).min())

def summarize_metrics(
    weekly_ret_net: pd.Series,
    cost_series: pd.Series,
    turnover_series: pd.Series | None = None
) -> Dict[str, float]:
    eq = equity_curve(weekly_ret_net)
    years = len(weekly_ret_net) / WEEKS_PER_YEAR
    cost_annual = float(cost_series.sum()) / max(1e-9, years)

    avg_monthly_turnover = 0.0
    if turnover_series is not None and len(turnover_series) > 0:
        rebal_mask = turnover_series > 1e-12
        if rebal_mask.any():
            avg_monthly_turnover = float(turnover_series[rebal_mask].mean())

    return {
        "ann_return": annualize_return(weekly_ret_net),
        "sharpe": sharpe_ratio(weekly_ret_net),
        "sortino": sortino_ratio(weekly_ret_net),
        "max_dd": max_drawdown(eq),
        "turnover": avg_monthly_turnover,
        "cost_drag": cost_annual
    }
