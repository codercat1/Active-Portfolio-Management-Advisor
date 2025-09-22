# run.py — cross-platform task runner for Windows/Mac/Linux
import sys, subprocess

# i changed "python" to "sys.executable as it may be diff python interpreter in diff env such as virtualenv
TASKS = {
    "data": [
        [sys.executable, "-m", "src.data.pull",  "--cfg", "config/project.yaml"], 
        [sys.executable, "-m", "src.data.clean", "--cfg", "config/project.yaml"],
    ],
    "features": [
        [sys.executable, "-m", "src.features.build", "--cfg", "config/project.yaml"],
    ],
    "test": [
        ["pytest", "-q"],
    ],
    "ui": [
        ["streamlit", "run", "src/ui/app.py", "--", "--cfg", "config/project.yaml"],
    ],
    "baselines": [
        [sys.executable, "-m", "src.backtest.run_baselines", "--cfg", "config/project.yaml"],
    ],
    "train-rl": [
    [sys.executable, "-m", "src.rl.train", "--cfg", "config/project.yaml",
    "--epochs", "120", "--lr", "0.02",
    "--train_cutoff", "2020-12-31",
    "--init_tau", "2.0",
    "--risk_lambda", "0.0"]
    ],

}

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        print("Usage: python run.py [data|features|test|ui]")
        sys.exit(1)
    for cmd in TASKS[sys.argv[1]]:
        print(">", " ".join(cmd))
        subprocess.check_call(cmd)

if __name__ == "__main__":
    main()
