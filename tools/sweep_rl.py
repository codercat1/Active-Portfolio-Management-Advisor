import os, json, shutil, subprocess, time, yaml, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG_ORIG = ROOT / "config" / "project.yaml"
ART = ROOT / "artifacts"
VAR = ART / "variants"; VAR.mkdir(parents=True, exist_ok=True)

presets = [
    ("conservative", {"cap":0.10, "tau":3.0, "risk":0.10, "lr":"0.02", "ep":"120"}),
    ("balanced",     {"cap":0.10, "tau":2.0, "risk":0.05, "lr":"0.02", "ep":"120"}),
    ("aggressive",   {"cap":0.15, "tau":1.5, "risk":0.025,"lr":"0.02", "ep":"120"}),
]

def run_one(tag, cap, tau, risk, lr, ep):
    # Read base cfg to get the canonical train_end (so don't leak validation)
    cfg = yaml.safe_load(CFG_ORIG.read_text())
    train_end = cfg["train_end"]

    # Write a temp cfg overriding only weight_cap for this preset
    cfg["weight_cap"] = cap
    tmp_cfg = ROOT / f"config/tmp_{tag}.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg))

    # Train using cfg['train_end'] as the cutoff
    cmd = [
        sys.executable, "-m", "src.rl.train", "--cfg", str(tmp_cfg),
        "--epochs", str(ep), "--lr", str(lr),
        "--train_cutoff", train_end,
        "--init_tau", str(tau), "--risk_lambda", str(risk)
    ]
    print("\n>>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)

    # Stash artifacts for this preset
    outdir = VAR / tag
    outdir.mkdir(exist_ok=True)
    for f in ["metrics_rl_policy.json", "equity_rl_policy.csv", "weights_rl_policy.csv"]:
        src = ART / f
        if src.exists():
            shutil.copy2(src, outdir / f)

    # Report summary
    m = json.load(open(outdir / "metrics_rl_policy.json"))
    s = m["summary"]
    print(f"{tag.upper()}: ann={s['ann_return']:.2%} sharpe={s['sharpe']:.2f} "
          f"maxDD={s['max_dd']:.2%} cost={s['cost_drag']:.4f}")

def main():
    for tag, p in presets:
        run_one(tag, p["cap"], p["tau"], p["risk"], p["lr"], p["ep"])

if __name__ == "__main__":
    main()
