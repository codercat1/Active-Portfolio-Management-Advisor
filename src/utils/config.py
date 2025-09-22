import yaml
from pathlib import Path

def load_cfg(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def project_root():
    # naive root discovery: .../src/utils/config.py -> project root
    return Path(__file__).resolve().parents[2]
