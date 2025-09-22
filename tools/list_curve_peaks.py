# tools/list_curve_peaks.py
import argparse
import pathlib as p
import sys
import pandas as pd

ART = p.Path("artifacts/curves")

def summarize_one(csv_path: p.Path):
    df = pd.read_csv(csv_path)
    need = {"epoch", "val_sharpe", "train_sharpe"}
    if not need.issubset(df.columns):
        missing = ", ".join(sorted(need - set(df.columns)))
        raise ValueError(f"{csv_path.name} missing columns: {missing}")

    # row where validation Sharpe is maximal
    i = int(df["val_sharpe"].idxmax())
    r = df.loc[i]

    return {
        "tag": csv_path.stem,
        "epochs": int(df["epoch"].max()),
        "val_peak": float(r["val_sharpe"]),
        "epoch_at_peak": int(r["epoch"]),
        "train_at_peak": float(r["train_sharpe"]),
        "val_last": float(df["val_sharpe"].iloc[-1]),
        "train_last": float(df["train_sharpe"].iloc[-1]),
    }

def main():
    ap = argparse.ArgumentParser(description="List best validation Sharpe per curve CSV.")
    ap.add_argument("--pattern", default="*.csv",
                    help="Glob under artifacts/curves/ (e.g. 'linear_*.csv' or 'mlp_*.csv').")
    ap.add_argument("--top", type=int, default=0, help="Show only top N by val_peak.")
    ap.add_argument("--save", default="", help="Optional path to save the table as CSV.")
    args = ap.parse_args()

    if not ART.exists():
        sys.exit("No 'artifacts/curves' folder found. Run training with --log_curve 1 first.")

    files = sorted(ART.glob(args.pattern))
    if not files:
        sys.exit(f"No curve CSVs matched pattern: {args.pattern}")

    rows = []
    for f in files:
        try:
            rows.append(summarize_one(f))
        except Exception as e:
            print(f"[skip] {f.name}: {e}", file=sys.stderr)

    if not rows:
        sys.exit("No valid curve CSVs to summarize.")

    pd.options.display.float_format = "{:.4f}".format
    tab = pd.DataFrame(rows).sort_values("val_peak", ascending=False)
    if args.top > 0:
        tab = tab.head(args.top)

    # nice column order
    cols = ["tag", "val_peak", "epoch_at_peak", "train_at_peak", "val_last", "train_last", "epochs"]
    tab = tab[[c for c in cols if c in tab.columns]]

    print(tab.to_string(index=False))

    if args.save:
        out = p.Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(out, index=False)
        print("\nSaved:", out)

if __name__ == "__main__":
    main()
