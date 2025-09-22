from src.utils.config import load_cfg, project_root
from pathlib import Path

cfg = load_cfg("config/project.yaml"); root = project_root()
uf = cfg["universe_file"]
path = (root / uf).resolve()
print("Config universe_file ->", uf)
print("Resolved path       ->", path)
tickers = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]
print("Ticker count        ->", len(tickers))
print("First 10 tickers    ->", tickers[:10])
