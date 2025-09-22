# tools/build_universe_asof_2020eoy.py
# Build a frozen investable universe as of 2020-12-31 for fair 2021–2024 testing.

import pandas as pd
from pathlib import Path
from src.utils.config import load_cfg, project_root

ASOF = pd.Timestamp("2021-01-01")  # first test day (weekly W-FRI)
MIN_WEEKS_HISTORY = 52             # ensure 1y history exists before ASOF 

def main():
    cfg = load_cfg("config/project.yaml")
    root = project_root()

    # Weekly prices (long MultiIndex)
    prices_long = pd.read_parquet(root / cfg["proc_prices_path"])
    prices_wide = prices_long["Adj Close"].unstack("ticker").sort_index()

    # Find the on or before ASOF weekly date to be robust to holiday/calendar quirks.
    idx = prices_wide.index
    if ASOF not in idx:
        # nearest date <= ASOF
        prev_idx = idx[idx <= ASOF]
        if len(prev_idx) == 0:
            raise RuntimeError("No data on/before ASOF for weekly prices.")
        asof_dt = prev_idx.max()
    else:
        asof_dt = ASOF

    # 1) Names that are actually live (non-NaN) at ASOF
    live = prices_wide.loc[asof_dt].dropna().index

    # 2) require enough pre-2021 history for feature availability
    # Count non-NaN weekly observations in the trailing window BEFORE ASOF.
    hist = prices_wide.loc[:asof_dt].iloc[:-1]  # strict past
    good_hist = hist.tail(MIN_WEEKS_HISTORY).notna().sum(axis=0)
    have_min_hist = good_hist[good_hist >= MIN_WEEKS_HISTORY].index

    frozen = sorted(set(live).intersection(set(have_min_hist)))

    out_path = root / "config" / "universe_2020eoy.txt"
    out_path.write_text("\n".join(frozen) + "\n")

    print(f"ASOF weekly date used: {asof_dt.date()}")
    print(f"Universe size @2020-12-31 (live at ASOF): {len(live)}")
    print(f"Universe with >= {MIN_WEEKS_HISTORY} prior weeks: {len(have_min_hist)}")
    print(f"Final frozen universe size: {len(frozen)}")
    print(f"Wrote: {out_path.resolve()}")

if __name__ == "__main__":
    main()
