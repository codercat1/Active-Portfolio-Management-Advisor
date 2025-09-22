# src/backtest/plots.py
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

def plot_equity(equity: pd.Series, dd: pd.Series, out_path: Path, title: str):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    equity.plot(ax=ax, label="Equity")
    ax2 = ax.twinx()
    dd.plot(ax=ax2, label="Drawdown", linestyle="--")
    ax.set_title(title)
    ax.set_ylabel("Equity")
    ax2.set_ylabel("Drawdown")
    ax.legend(loc="upper left")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
