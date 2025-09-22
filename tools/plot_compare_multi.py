# tools/plot_compare_multi.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def load(path):
    if not Path(path).exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[(df["date"] >= "2021-01-01") & (df["date"] <= "2024-12-31")]
    return df.set_index("date")["equity"]

curves = {
    "EW"        : load("artifacts/equity_baseline_EW.csv"),
    "MOM"       : load("artifacts/equity_baseline_MOM.csv"),
    "RL Linear" : load("artifacts/equity_rl_linear.csv"),
    "RL MLP"    : load("artifacts/equity_rl_mlp.csv"),
}

ax = None
for name, s in curves.items():
    if s is not None:
        ax = s.plot(ax=ax, label=name)
if ax is None:
    raise SystemExit("No equity files found to plot.")

ax.set_title("Equity (2021–2024, net of costs)")
ax.legend()
plt.tight_layout()
Path("figures").mkdir(parents=True, exist_ok=True)
plt.savefig("figures/compare_EW_MOM_RL_LINEAR_RL_MLP.png", dpi=140)
print("Saved: figures/compare_EW_MOM_RL_LINEAR_RL_MLP.png")
