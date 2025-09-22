import argparse, math, json, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART  = ROOT / "artifacts"
FIGS = ROOT / "figures"

def run_train(cfg_path: str, epochs: int, lr: float, cutoff: str, tau: float, lam: float, policy: str = "linear", hidden: int = 16):
    cmd = [
        sys.executable, "-m", "src.rl.train",
        "--cfg", cfg_path,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--train_cutoff", cutoff,
        "--init_tau", str(tau),
        "--risk_lambda", str(lam),
    ]
    if policy == "mlp":
        cmd += ["--policy", "mlp", "--hidden", str(hidden)]
    else:
        cmd += ["--policy", "linear"]
    print("\n>>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)

def metrics_on_window(equity_csv: Path, start: str, end: str):
    df = pd.read_csv(equity_csv, parse_dates=["date"])
    seg = df[(df["date"] >= start) & (df["date"] <= end)]
    if seg.empty:
        return {"ann":0.0, "sharpe":0.0, "maxdd":0.0}
    r = seg["equity"].pct_change().fillna(0.0)
    W = 52.0
    years = len(r)/W if len(r) else 0.0
    ann = ((1+r).prod())**(1/years) - 1 if years>0 else 0.0
    sd = float(r.std(ddof=0))
    sh = (float(r.mean())/sd)*math.sqrt(W) if sd>0 else 0.0
    maxdd = float((seg["equity"]/seg["equity"].cummax() - 1).min())
    return {"ann":ann, "sharpe":sh, "maxdd":maxdd}

def copy_candidate(tag: str, src_equity: Path, src_weights: Path, src_metrics: Path):
    dst = ART / "candidates" / tag
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_equity,  dst / "equity_rl_policy.csv")
    shutil.copy2(src_weights, dst / "weights_rl_policy.csv")
    shutil.copy2(src_metrics, dst / "metrics_rl_policy.json")
    return dst

def pick_best(candidates_root: Path, val_start: str, val_end: str):
    best = None
    rows = []
    for d in sorted(candidates_root.glob("*")):
        eq = d / "equity_rl_policy.csv"
        if not eq.exists(): 
            continue
        m = metrics_on_window(eq, val_start, val_end)
        rows.append((d.name, m))
        if (best is None or 
            m["sharpe"] > best[1]["sharpe"] or 
            (abs(m["sharpe"] - (best[1]["sharpe"])) < 1e-9 and m["maxdd"] > best[1]["maxdd"])):  # less negative is better -> higher value
            best = (d, m)
    # print a small leaderboard
    print("\n=== Validation leaderboard (Sharpe desc) ===")
    for name, m in sorted(rows, key=lambda x: (x[1]["sharpe"], -x[1]["maxdd"]), reverse=True):
        print(f"{name:28s}  Sharpe={m['sharpe']:.3f}  Ann={m['ann']:.2%}  MaxDD={m['maxdd']:.2%}")
    if best is None:
        raise RuntimeError("No candidates found.")
    print("\nChosen:", best[0].name, "=>", best[1])
    return best

def make_ship_folder(name_hint: str | None = None):
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    ship = ART / (name_hint if name_hint else f"ship_{stamp}")
    ship.mkdir(parents=True, exist_ok=True)
    return ship

def freeze_bundle(ship: Path, winner_dir: Path):
    # RL artifacts (winner)
    for f in ["equity_rl_policy.csv","weights_rl_policy.csv","metrics_rl_policy.json"]:
        shutil.copy2(winner_dir / f, ship / f)

    # Baselines (if present)
    for f in ["equity_baseline_EW.csv","equity_baseline_MOM.csv"]:
        src = ART / f
        if src.exists():
            shutil.copy2(src, ship / f)

    # Config + universe
    shutil.copy2(ROOT / "config" / "project.yaml", ship / "project_frozen.yaml")
    uni = ROOT / "config" / "universe_2020eoy.txt"
    if uni.exists():
        shutil.copy2(uni, ship / "universe_2020eoy.txt")

    # Reasons (run against the chosen weights into ship folder)
    weights_path = ship / "weights_rl_policy.csv"
    reasons_path  = ship / "reasons_rl_policy.csv"
    cmd = [sys.executable, "-m", "tools.export_reasons", "--weights", str(weights_path), "--out", str(reasons_path)]
    print("\n>>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)

    # Figures (generate comparison if possible; copy whatever exists)
    try:
        subprocess.check_call([sys.executable, "tools/plot_comparison.py"], cwd=ROOT)
    except Exception as e:
        print("plot_comparison.py failed or not present:", e)
    for f in ["rl_equity.png","baseline_EW_equity.png","baseline_MOM_equity.png","compare_EW_MOM_RL.png"]:
        src = FIGS / f
        if src.exists():
            shutil.copy2(src, ship / f)

    # README
    (ship / "README_ship.txt").write_text(
        f"""Frozen baseline bundle
        -----------------------
        Folder: {ship.as_posix()}
        From:   {winner_dir.name}

        Includes:
        - RL: equity_rl_policy.csv, weights_rl_policy.csv, metrics_rl_policy.json, reasons_rl_policy.csv
        - Baselines: equity_baseline_EW.csv, equity_baseline_MOM.csv 
        - Config snapshot: project_frozen.yaml, universe_2020eoy.txt 
        """
    )

def main():
    import yaml  # ensure available at file top if you prefer
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/project.yaml")
    ap.add_argument("--train_cutoff", default=None, help="If omitted, uses cfg['train_end'].")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.8, 1.0, 1.2, 1.6, 2.0])
    ap.add_argument("--lambdas", nargs="+", type=float, default=[0.01, 0.03, 0.05, 0.07])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--policy", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--val_start", default=None, help="If omitted, uses cfg['val_start'].")
    ap.add_argument("--val_end",   default=None, help="If omitted, uses cfg['val_end'].")
    ap.add_argument("--ship_name", default=None, help="Optional fixed folder name for the ship bundle")
    args = ap.parse_args()

    # --- read config once
    cfg_path = ROOT / args.cfg
    cfg = yaml.safe_load(cfg_path.read_text())

    # Train cutoff: default to cfg['train_end'] (avoids training on validation)
    train_cutoff = args.train_cutoff or cfg["train_end"]

    # Validation window: default to cfg values if not provided
    val_start = args.val_start or cfg["val_start"]
    val_end   = args.val_end   or cfg["val_end"]

    candidates_root = ART / "candidates"
    candidates_root.mkdir(parents=True, exist_ok=True)

    # 1) Run grid and stash candidates
    for tau in args.taus:
        for lam in args.lambdas:
            run_train(args.cfg, args.epochs, args.lr, train_cutoff, tau, lam,
                      policy=args.policy, hidden=args.hidden)
            tag = f"{args.policy}_tau{str(tau).replace('.','p')}_lam{str(lam).replace('.','p')}"
            dst = copy_candidate(tag,
                                 ART / "equity_rl_policy.csv",
                                 ART / "weights_rl_policy.csv",
                                 ART / "metrics_rl_policy.json")
            m = metrics_on_window(dst / "equity_rl_policy.csv", val_start, val_end)
            (dst / "VAL_metrics.txt").write_text(
                f"VAL ann={m['ann']:.2%}  Sharpe={m['sharpe']:.2f}  MaxDD={m['maxdd']:.2%}\n"
            )
            print(f"Saved candidate -> {dst}")

    # 2) Pick best on validation
    winner_dir, _ = pick_best(candidates_root, val_start, val_end)

    # 3) Freeze ship bundle
    ship = make_ship_folder(args.ship_name)
    freeze_bundle(ship, winner_dir)

    print("\n Done.")
    print("  Winner:", winner_dir.name)
    print("  Ship bundle:", ship.as_posix())


if __name__ == "__main__":
    main()
