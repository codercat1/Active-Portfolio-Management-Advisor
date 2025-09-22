# tools/plot_generalization_curve.py
import argparse, pathlib as p
import pandas as pd
import matplotlib.pyplot as plt

ART = p.Path("artifacts/curves")
FIG = p.Path("figures")

def pick_latest_csv():
    cs = sorted(ART.glob("*.csv"))
    if not cs:
        raise SystemExit("No curve CSVs found in artifacts/curves/. Run training with --log_curve 1.")
    return cs[-1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="curve tag, e.g., linear_tau1p2_lam0p05")
    args = ap.parse_args()

    csv_path = ART / f"{args.tag}.csv" if args.tag else pick_latest_csv()
    df = pd.read_csv(csv_path)
    if df.empty:
        raise SystemExit(f"Empty curve CSV: {csv_path}")

    # Plot Train vs Val Sharpe across epochs
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"curve_{csv_path.stem}.png"

    plt.figure(figsize=(7.5,4.5))
    plt.plot(df["epoch"], df["train_sharpe"], label="Train Sharpe")
    plt.plot(df["epoch"], df["val_sharpe"],   label="Val Sharpe")
    plt.xlabel("Epoch")
    plt.ylabel("Sharpe")
    plt.title(f"Generalization curve — {csv_path.stem}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    print("Saved:", out)

if __name__ == "__main__":
    main()
