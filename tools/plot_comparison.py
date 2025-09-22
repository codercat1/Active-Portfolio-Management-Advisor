import pandas as pd
import matplotlib.pyplot as plt

def load(path):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[df["date"].between("2021-01-01","2024-12-31")]
    return df.set_index("date")["equity"]

ew  = load("artifacts/equity_baseline_EW.csv")
mom = load("artifacts/equity_baseline_MOM.csv")
rl  = load("artifacts/equity_rl_policy.csv")

ax = ew.plot(label="EW")
mom.plot(ax=ax, label="MOM")
rl.plot(ax=ax, label="RL")
ax.set_title("Equity Curves (2021–2024, net of costs)")
ax.legend()
plt.tight_layout()
plt.savefig("figures/compare_EW_MOM_RL.png", dpi=140)
print("Saved: figures/compare_EW_MOM_RL.png")

