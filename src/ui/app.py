# src/ui/app.py
# Full Streamlit app with DEV + RETAIL modes and optional Ollama explanations
# - DEV (APP_MODE=dev): shows Live Update controls, window picker, RL(latest)
# - RETAIL: clean UI. Ollama explanation button appears if reasons exist and Ollama is reachable.
#
# Launch examples:
#   RETAIL:
#     $env:APP_MODE="retail"
#     $env:OLLAMA_HOST="http://localhost:11434"
#     $env:OLLAMA_MODEL="qwen2.5:3b"
#     streamlit run src/ui/app.py -- --cfg config/project.yaml
#
#   DEV:
#     $env:APP_MODE="dev"; $env:SHOW_LATEST="1"
#     $env:OLLAMA_HOST="http://localhost:11434"; $env:OLLAMA_MODEL="qwen2.5:3b"
#     streamlit run src/ui/app.py -- --cfg config/project.yaml

import os, re, json
import sys
import requests
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import math
import subprocess
from glob import glob
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st

from src.utils.config import load_cfg

st.set_page_config(page_title="Advisor Bot", layout="wide")

APP_MODE = os.getenv("APP_MODE", "retail").lower()  # 'retail' | 'dev'


# ----------------------- Helpers & caches -----------------------
def project_root() -> Path:
    return PROJECT_ROOT


@st.cache_data(show_spinner=False)
def load_csv_cached(p: Path):
    return pd.read_csv(p, parse_dates=["date"]) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_parquet_cached(path: Path, cols=None):
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if cols:
        cols = [c for c in cols if c in df.columns]
        df = df[cols]
    return df


@st.cache_data(show_spinner=False)
def read_cfg_cached(cfg_path: str):
    return load_cfg(cfg_path)


def slice_to_window(eq_df: pd.DataFrame, mode: str = "test"):  # 'val'|'test'|'full'
    start = end = None
    if mode in {"val", "test"}:
        try:
            cfg = read_cfg_cached(str(project_root() / "config" / "project.yaml"))
            if mode == "val":
                start = pd.to_datetime(cfg.get("val_start")) if cfg.get("val_start") else None
                end = pd.to_datetime(cfg.get("val_end")) if cfg.get("val_end") else None
            else:
                start = pd.to_datetime(cfg.get("test_start")) if cfg.get("test_start") else None
                end = pd.to_datetime(cfg.get("test_end")) if cfg.get("test_end") else None
        except Exception:
            start = end = None
    if start is not None:
        eq_df = eq_df.loc[eq_df["date"] >= start]
    if end is not None:
        eq_df = eq_df.loc[eq_df["date"] <= end]
    return eq_df, start, end


def quick_metrics(eq_df: pd.DataFrame) -> Tuple[float, float, float, float]:
    if eq_df is None or eq_df.empty:
        return 0.0, 0.0, 0.0, 0.0
    r = eq_df["equity"].pct_change().fillna(0.0)
    W = 52
    years = len(r) / W if len(r) else 0
    ann = ((1 + r).prod()) ** (1 / years) - 1 if years > 0 else 0.0
    sd = float(r.std(ddof=0))
    sh = (float(r.mean()) / sd) * math.sqrt(W) if sd > 0 else 0.0
    eq = eq_df["equity"].astype(float)
    dd = float((eq / eq.cummax() - 1).min()) if len(eq_df) else 0.0
    cost_sum = float(eq_df.get("cost", 0.0).sum())
    cost_annual = (cost_sum / years) if years > 0 else 0.0
    return ann, sh, dd, cost_annual


# ----------------------- Shell runner for Live Update -----------------------
def run_steps(steps, title="Running") -> bool:
    with st.status(title, expanded=True) as status:
        for label, cmd in steps:
            st.write(f"**$ {' '.join(cmd)}**")
            try:
                res = subprocess.run(cmd, cwd=project_root(), capture_output=True, text=True)
            except Exception as e:
                status.update(state="error")
                st.error(f"Failed: {label} — {e}")
                return False
            if res.stdout:
                st.code(res.stdout)
            if res.stderr:
                st.code(res.stderr)
            if res.returncode != 0:
                status.update(state="error")
                st.error(f"Step failed: {label}")
                return False
        status.update(state="complete")
    return True


# ----------------------- Ollama explanation -----------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
# OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")


def have_ollama() -> bool:
    try:
        import requests  # noqa: F401
    except Exception:
        return False
    # We’ll catch connectivity errors at call time
    return bool(OLLAMA_MODEL)


# ----------------------- Guardrails & fallback -----------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

def _clean_explanation(text: str) -> str:
    """Strip code/markdown/hashtags/disclaimers; collapse to clean prose."""
    if not text:
        return ""
    text = re.sub(r"```.*?```", "", text, flags=re.S)     # fenced code
    text = re.sub(r"`[^`]+`", "", text)                   # inline code
    text = re.sub(r"^\s*#{1,6}.*$", "", text, flags=re.M) # headers
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.M)   # bullets
    text = re.sub(r"^\s*\|.*\|\s*$", "", text, flags=re.M)# tables
    text = re.sub(r"(?:^|\s)#[\w-]+", " ", text)          # hashtags
    text = re.sub(r"(?i)\bthis\s+is\s+not\s+financial\s+advice\b\.?", "", text)
    text = re.sub(r"(?i)\bconsult\s+(with\s+)?a\s+financial\s+advisor\b\.?", "", text)
    text = re.sub(r"(?i)\bas an ai (language )?model\b.*?$", "", text)
    text = re.sub(r"(pandas|DataFrame|plt\.|import\s+\w+|csv|def\s+\w+\()", "", text, flags=re.I)
    text = re.sub(r"[ \t]+\n", " ", text)
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _to_single_paragraph(text: str, max_sentences: int = 5, min_words: int = 18) -> str:
    """Clamp to N sentences; ensure we return something substantive."""
    text = text.strip()
    if not text:
        return ""
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    if not sentences:
        return ""
    out = " ".join(sentences[:max_sentences])
    if len(out.split()) < min_words and len(sentences) > max_sentences:
        out = " ".join(sentences[:max_sentences + 1])
    return re.sub(r"\s{2,}", " ", out).strip()


def _is_offtopic(txt: str) -> bool:
    """Reject drift: ROI, code, tables, headers, etc."""
    t = (txt or "").lower()
    bad_phrases = [
        "i can help you", "here's a summary", "heres a summary",
        "based on the information provided", "without more context",
        "which specific stocks", "top performers:", "i can't provide financial advice",
        "roi", "return on investment", "cagr", "sharpe", "price target",
        "dividend yield",
        "```", "import ", "plt.", "dataframe", "csv", " def "
    ]
    if any(p in t for p in bad_phrases):
        return True
    if "?" in t:  # never ask questions
        return True
    if re.search(r"^\s*\|.*\|\s*$", txt, flags=re.M):  # markdown table row
        return True
    if re.search(r"^\s*#{1,6}\s+\w+", txt, flags=re.M):  # markdown header
        return True
    return False


def _strip_generic_intros(text: str) -> str:
    """Scrub generic intros that sometimes leak through."""
    if not text:
        return ""
    text = text.strip()
    text = re.sub(r"(?i)^(i can help you|here(?:'|’)s (?:a )?summary|based on the information provided)\W+", "", text)
    text = re.sub(r"(?i)^as an ai.*?$", "", text)
    return text.strip()


def _fallback_from_reasons(df: pd.DataFrame, date_txt: str, tag: str) -> str:
    """Deterministic paragraph if the LLM drifts (counts are per-ticker)."""
    df = df.copy()

    mom_cols = [c for c in ["ret_52_z", "ret_26_z", "ret_4_z",
                            "12m mom z", "6m mom z", "1m mom z"] if c in df.columns]
    vol_cols = [c for c in ["vol_13_z", "vol_4_z", "3m vol z", "1m vol z"] if c in df.columns]
    dd_col  = "dd_1y_z" if "dd_1y_z" in df.columns else ("1y dd z" if "1y dd z" in df.columns else None)

    strong_pos = (df[mom_cols] > 0.8).any(axis=1).sum() if mom_cols else 0
    strong_neg = (df[mom_cols] < -0.8).any(axis=1).sum() if mom_cols else 0
    low_vol    = (df[vol_cols] < -0.8).any(axis=1).sum() if vol_cols else 0
    high_vol   = (df[vol_cols] > 0.8).any(axis=1).sum() if vol_cols else 0
    dd_shallow = (df[dd_col] < -0.8).sum() if dd_col else 0

    cap_hits = 0
    if "cap_hit" in df.columns:
        cap_hits = int((df["cap_hit"].astype(str).str.strip().str.lower().isin(["true", "(cap)"])).sum())

    examples = ", ".join(df["ticker"].dropna().astype(str).head(4).tolist())

    return (
        f"As of {date_txt} (bundle {tag}), the top holdings tilt toward recent leaders with positive momentum "
        f"(~{strong_pos} names with strong 12m/6m/1m z-scores) and away from laggards (~{strong_neg}). "
        f"Volatility screens emphasize stability, with ~{low_vol} low-volatility names outweighing ~{high_vol} high-vol flags, "
        f"and many names showing relatively shallow one-year drawdowns (~{dd_shallow}). "
        f"The per-name weight cap limits concentration—about {cap_hits} positions are at the cap—so exposure is spread across multiple leaders. "
        f"Examples include {examples}."
    )


def _dbg_build_bullets(view: pd.DataFrame) -> str:
    """Exactly what we send to the model (useful for DEV debugging)."""
    col_map = {
        "ret_52_z": "12m mom z", "ret_26_z": "6m mom z", "ret_4_z": "1m mom z",
        "vol_13_z": "3m vol z",  "vol_4_z": "1m vol z",  "dd_1y_z": "1y dd z",
        "12m mom z": "12m mom z", "6m mom z": "6m mom z", "1m mom z": "1m mom z",
        "3m vol z": "3m vol z",   "1m vol z": "1m vol z", "1y dd z": "1y dd z",
    }
    present = [c for c in col_map if c in view.columns]
    lines = []
    for _, r in view.iterrows():
        w = float(r.get("weight (%)", r.get("weight_pct", 0.0)) or 0.0)
        parts = [f"{r['ticker']}: {w:.2f}%"]
        for raw, nice in col_map.items():
            if raw in present and pd.notna(r.get(raw)):
                parts.append(f"{nice}={float(r[raw]):+.1f}σ")
        if str(r.get("cap_hit","")).strip() in {"(cap)", "True", "true"}:
            parts.append("(cap)")
        lines.append(" • " + ", ".join(parts))
    return "\n".join(lines[:10]).strip()


def explain_with_ollama(top_rows: pd.DataFrame, latest_date: pd.Timestamp, tag: str) -> str | None:
    """
    Call local Ollama and return ONE clean paragraph (exactly 5 sentences).
    Strictly grounded in the reasons table. If the LLM drifts, returns a deterministic fallback.
    """
    if top_rows is None or top_rows.empty:
        return None

    OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    TEMP = float(os.getenv("OLLAMA_TEMP", "0.1"))  # lower = less imaginative

    # ---------- Build compact, model-friendly bullets from the table ----------
    # Accept both raw and friendly column names.
    col_map = {
        "ret_52_z": "12m mom z", "ret_26_z": "6m mom z", "ret_4_z": "1m mom z",
        "vol_13_z": "3m vol z",  "vol_4_z": "1m vol z",  "dd_1y_z": "1y dd z",
        "12m mom z":"12m mom z", "6m mom z":"6m mom z", "1m mom z":"1m mom z",
        "3m vol z":"3m vol z",   "1m vol z":"1m vol z", "1y dd z":"1y dd z",
    }
    present = [c for c in col_map if c in top_rows.columns]

    lines, input_tickers = [], []
    for _, r in top_rows.iterrows():
        ticker = str(r["ticker"])
        input_tickers.append(ticker)
        w = float(r.get("weight (%)", r.get("weight_pct", 0.0)) or 0.0)
        parts = [f"{ticker}: weight={w:.2f}%"]
        for raw, nice in col_map.items():
            if raw in present and pd.notna(r.get(raw)):
                parts.append(f"{nice}={float(r[raw]):+.1f}σ")
        if str(r.get("cap_hit", "")).strip() in {"(cap)", "True", "true"}:
            parts.append("cap=1")
        lines.append("; ".join(parts))
    bullets = "\n".join(lines[:10]).strip()

    if not bullets:
        return _fallback_from_reasons(top_rows, str(latest_date.date()), tag) + " [[FALLBACK]]"

    # ---------- Structured prompt with hard constraints ----------
    # We use XML-style tags to make post-validation reliable.
    system_msg = (
        "You are a portfolio explanation assistant.\n"
        "ONLY use the provided list. Do NOT invent statistics or ask questions.\n"
        "Prose must be exactly five sentences, one paragraph, no lists/markdown/code/emojis/hashtags/disclaimers."
    )
    user_msg = f"""<task>
<date>{latest_date.date()}</date>
<bundle>{tag}</bundle>
<guidance>Explain why these top holdings were selected using ONLY: weights, momentum z-scores (12m/6m/1m), volatility z-scores (3m/1m), 1y drawdown z, and (cap) flags. Focus on leaders vs laggards, stability vs risk, and concentration limits from caps.</guidance>
<list>
{bullets}
</list>
<requirements>
- Output exactly five sentences in one paragraph.
- Mention the date and the bundle name explicitly.
- Mention at least two tickers from the list.
- No numbers that are not present or simple counts you infer from signs (e.g., "more low-vol than high-vol" is OK; ROI/std dev/Sharpe/CAGR are NOT OK).
- No code, tables, bullets, or markdown.
</requirements>
</task>
"""

    payload = {
        "model": OLLAMA_MODEL,
        "system": system_msg,
        "prompt": user_msg,
        "stream": False,
        "options": {
            "temperature": TEMP,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_predict": 200,
            # Stop sequences to kill generic/openings or code/tables
            "stop": [
                "```","```python","###","##","\n- ","\n* ","\n|",
                "I can help you","Here's a summary","Based on the information provided",
                "ROI","Return on investment","CAGR","Sharpe","price target",
                "import ","plt.","DataFrame"
            ],
        },
    }
    # Allow smaller context to fit RAM
    num_ctx = os.getenv("OLLAMA_NUM_CTX")
    if num_ctx:
        try:
            payload["options"]["num_ctx"] = int(num_ctx)
        except Exception:
            pass

    # ---------- Call Ollama ----------
    try:
        resp = requests.post(f"{OLLAMA_HOST}/api/generate", json=payload, timeout=60)
    except Exception as e:
        return f"(Ollama connection error: {e})"
    if resp.status_code != 200:
        return f"(Ollama error: HTTP {resp.status_code} {resp.text[:200]})"

    raw = (resp.json() or {}).get("response", "") or ""
    cleaned = _strip_generic_intros(_clean_explanation(raw))
    paragraph = _to_single_paragraph(cleaned, max_sentences=5, min_words=18)

    # ---------- Validation: must be grounded & formatted ----------
    def _tickers_in_text(txt: str, names: list[str]) -> int:
        if not txt: return 0
        tset = set(n.upper().replace("-", "").replace(".", "") for n in names if isinstance(n, str))
        found = 0
        for token in re.findall(r"[A-Z][A-Z0-9\-\.]{1,6}", txt.upper()):
            norm = token.replace("-", "").replace(".", "")
            if norm in tset:
                found += 1
        return found

    def _has_date_and_bundle(txt: str) -> bool:
        return str(latest_date.date()) in txt and str(tag) in txt

    # Fail any boilerplate/generic/table/code/question or missing constraints
    if (
        (not paragraph)
        or _is_offtopic(paragraph)
        or _tickers_in_text(paragraph, input_tickers) < 2
        or not _has_date_and_bundle(paragraph)
        or len(re.split(r'(?<=[.!?])\s+', paragraph.strip())) != 5
    ):
        return _fallback_from_reasons(top_rows, str(latest_date.date()), tag) + " [[FALLBACK]]"

    return paragraph + " [[LLM]]"



# ----------------------- Pages -----------------------
def page_data_lineage():
    root = project_root()
    st.title("Financial Advisor Bot — Data Lineage")

    st.sidebar.header("Filters")
    stage = st.sidebar.selectbox("Stage", ["features", "weekly", "raw"])
    ticker = st.sidebar.text_input("Ticker (e.g., AAPL)", "AAPL")
    start_txt = st.sidebar.text_input("Start (YYYY-MM-DD)", "")
    end_txt = st.sidebar.text_input("End (YYYY-MM-DD)", "")
    start = pd.to_datetime(start_txt) if start_txt else None
    end = pd.to_datetime(end_txt) if end_txt else None

    if stage == "raw":
        p = root / "data_raw" / "ohlcv.parquet"
        df = load_parquet_cached(p)
        if df is not None:
            df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"])
            if ticker:
                df = df[df["ticker"] == ticker]
            if start is not None:
                df = df[df["date"] >= start]
            if end is not None:
                df = df[df["date"] <= end]
            st.subheader("Raw (daily OHLCV)")
            st.write(f"{len(df):,} rows")
            st.dataframe(df.head(200))
        else:
            st.warning("raw file not found — run `python -m src.data.pull --cfg config/project.yaml`.")

    if stage == "weekly":
        p = root / "data_proc" / "prices.parquet"
        df = load_parquet_cached(p)
        if df is not None:
            df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"])
            if ticker:
                df = df[df["ticker"] == ticker]
            if start is not None:
                df = df[df["date"] >= start]
            if end is not None:
                df = df[df["date"] <= end]
            st.subheader("Weekly Adj Close (W-FRI)")
            st.write(f"{len(df):,} rows")
            st.dataframe(df.head(200))
        else:
            st.warning("weekly file not found — run `python -m src.data.clean --cfg config/project.yaml`.")

    if stage == "features":
        p = root / "features" / "features.parquet"
        df = load_parquet_cached(p)
        if df is not None:
            df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"])
            if ticker:
                df = df[df["ticker"] == ticker]
            if start is not None:
                df = df[df["date"] >= start]
            if end is not None:
                df = df[df["date"] <= end]
            st.subheader("Features (ret_4, ret_26, ret_52, vol_4, vol_13, dd_1y)")
            st.write(f"{len(df):,} rows")
            st.dataframe(df.head(200))
        else:
            st.warning("features file not found — run `python -m src.features.build --cfg config/project.yaml`.")


def page_advisor():
    root = project_root()
    st.title("RL Portfolio Advisor (Frozen Bundles)")

    # ---------- DEV-only: Live update controls ----------
    if APP_MODE == "dev":
        st.sidebar.divider()
        st.sidebar.subheader("Live update")
        policy = st.sidebar.selectbox("RL Policy (for full retrain)", ["linear", "mlp"], index=0)
        epochs = st.sidebar.slider("Epochs (full retrain)", 20, 200, 80, 10)
        init_tau = st.sidebar.number_input("Temperature τ", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
        risk_lambda = st.sidebar.number_input("Risk λ", min_value=0.0, max_value=0.5, value=0.05, step=0.01)
        colA, colB = st.sidebar.columns(2)
        btn_quick = colA.button("Quick refresh")
        btn_full  = colB.button("Full retrain")

        if btn_quick or btn_full:
            steps = [
                ("pull",   [sys.executable, "-m", "src.data.pull",      "--cfg", "config/project.yaml"]),
                ("weekly", [sys.executable, "-m", "src.data.clean",     "--cfg", "config/project.yaml"]),
                ("feat",   [sys.executable, "-m", "src.features.build", "--cfg", "config/project.yaml"]),
                ("baselines",   [sys.executable, "-m", "src.backtest.run_baselines", "--cfg", "config/project.yaml"]),
                ("compare fig", [sys.executable, "tools/plot_comparison.py"]),
            ]

            if btn_full:
                # Always pass an explicit policy flag
                train_cmd = [
                    sys.executable, "-m", "src.rl.train",
                    "--cfg", "config/project.yaml",
                    "--epochs", str(epochs),
                    "--lr", "0.02",
                    "--train_cutoff", "2020-12-31",
                    "--init_tau", str(init_tau),
                    "--risk_lambda", str(risk_lambda),
                ]
                if policy == "mlp":
                    train_cmd += ["--policy", "mlp", "--hidden", "32"]
                else:
                    train_cmd += ["--policy", "linear"]
                steps.append(("rl-train", train_cmd))

            # Export reasons for the latest RL weights (works for both quick & full)
            steps.append(("reasons", [
                sys.executable, "-m", "tools.export_reasons",
                "--weights", "artifacts/weights_rl_policy.csv",
                "--out",     "artifacts/reasons_rl_policy.csv",
            ]))

            ok = run_steps(steps, title="Updating… (may take a while)")
            if ok:
                st.success("Update complete.")
                # Robust rerun (works across Streamlit versions)
                try:
                    st.rerun()
                except Exception:
                    st.experimental_rerun()

    # ---------- Discover bundles & build choices ----------
    art = root / "artifacts"
    pinned = os.getenv("SHIP_DIR", "").strip()
    ship_dirs = []
    if pinned:
        p = art / pinned
        if p.exists() and (p / "equity_rl_policy.csv").exists():
            ship_dirs = [p]
        elif APP_MODE == "dev":
            st.warning(f"SHIP_DIR={pinned} not found or missing equity file; auto-discovering.")
    if not ship_dirs:
        ship_dirs = sorted(
            [Path(p) for p in glob(str(art / "ship_*")) if (Path(p) / "equity_rl_policy.csv").exists()],
            key=lambda p: p.name, reverse=True
        )

    # Baselines
    p_ew  = art / "equity_baseline_EW.csv"
    p_mom = art / "equity_baseline_MOM.csv"

    choices = {}
    if p_ew.exists():  choices["Baseline — Equal Weight (EW)"] = ("baseline", p_ew)
    if p_mom.exists(): choices["Baseline — Momentum (MOM)"]    = ("baseline", p_mom)

    # Optional latest RL in DEV
    SHOW_LATEST = (APP_MODE == "dev") and (os.getenv("SHOW_LATEST", "0") == "1")
    p_rl_latest = art / "equity_rl_policy.csv"
    if SHOW_LATEST and p_rl_latest.exists():
        choices["RL (latest) [DEV]"] = ("baseline", p_rl_latest)

    # Frozen bundles
    for d in ship_dirs:
        choices[f"Frozen — {d.name}"] = ("ship", d / "equity_rl_policy.csv")

    if not choices:
        st.error(
            "No equity files found.\n\n"
            "Create a frozen bundle with:\n"
            "  python -m tools.grid_and_freeze --cfg config/project.yaml\n\n"
            "Or pin one via env var:\n"
            "  set SHIP_DIR=ship_YYYYMMDD_HHMM"
        )
        return

    pick = st.selectbox("Strategy / Result", list(choices.keys()))

    # Window picker (DEV) or default test window (RETAIL)
    if APP_MODE == "dev":
        mode_label = st.sidebar.radio("Metrics window", ["Validation (cfg)", "Test (cfg)", "Full"], index=1)
        mode = {"Validation (cfg)":"val", "Test (cfg)":"test", "Full":"full"}[mode_label]
    else:
        mode = "test"

    topk = st.sidebar.slider("Show top K names", 5, 25, 15, 1)

    # ---------- Equity + metrics ----------
    kind, target_path = choices[pick]
    eq_df_full = load_csv_cached(target_path)
    if eq_df_full is None:
        st.error(f"Could not read {target_path}")
        return

    eq_df_win, start, end = slice_to_window(eq_df_full.copy(), mode=mode)
    st.line_chart(eq_df_win.set_index("date")["equity"].rename(pick))
    ann, sh, dd, cost = quick_metrics(eq_df_win)
    st.markdown(f"**Ann:** {ann:.2%} **Sharpe:** {sh:.2f} **MaxDD:** {dd:.2%} **CostDrag:** {cost:.4f}")
    rng = f"{start.date()} -> {end.date()}" if (start is not None and end is not None) else "Full series"
    st.caption(f"Window: {rng}" + (f" · Source: {target_path}" if APP_MODE == "dev" else ""))

    # Helper to resolve ship paths from label text
    def ship_paths_from_label(lbl: str):
        if "Frozen" in lbl:
            tag = lbl.split("Frozen", 1)[1].strip(" —")
        else:
            parts = [p.strip() for p in lbl.split("—")]
            tag = parts[-1] if parts else lbl.strip()
        d = art / tag
        return d, d / "weights_rl_policy.csv", d / "reasons_rl_policy.csv"

    col1, col2 = st.columns([1, 1])

    if kind == "ship":
        ship_dir, w_path, r_path = ship_paths_from_label(pick)
        st.markdown(f"**Version:** Frozen — `{ship_dir.name}`")

        if not w_path.exists():
            col1.info("Weights not found in ship folder — did you freeze properly?")
            return

        # Latest weights row -> top K
        w = pd.read_csv(w_path)
        w_piv = w.pivot(index="date", columns="ticker", values="weight")
        w_piv.index = pd.to_datetime(w_piv.index)
        latest_dt = w_piv.index[-1]
        latest = w_piv.iloc[-1].dropna().sort_values(ascending=False)
        top_list = latest.head(topk).index.tolist()

        col1.subheader(f"Top {topk} Weights  @  {latest_dt.date()}")
        weights_tbl = latest.loc[top_list].rename("weight").reset_index()
        weights_tbl["weight (%)"] = (weights_tbl["weight"] * 100).round(2)
        col1.dataframe(weights_tbl[["ticker", "weight (%)"]])

        # Reasons table (if present)
        if r_path.exists():
            R = pd.read_csv(r_path, parse_dates=["date"])
            dt_reason = R["date"][R["date"] <= latest_dt].max()
            Rd = R[R["date"] == dt_reason].copy()
            Rd = Rd[Rd["ticker"].isin(top_list)]
            Rd["__order__"] = Rd["ticker"].map({t:i for i,t in enumerate(top_list)})
            Rd = Rd.sort_values("__order__")

            if Rd.empty:
                col2.info("No reasons for the latest date in this ship folder.")
            else:
                # Back-compat for earlier column names
                if "ret_26_z" not in Rd.columns and "ret_120_z" in Rd.columns:
                    Rd["ret_26_z"] = Rd["ret_120_z"]
                if "ret_4_z" not in Rd.columns and "ret_20_z" in Rd.columns:
                    Rd["ret_4_z"] = Rd["ret_20_z"]
                if "vol_4_z" not in Rd.columns and "vol_20_z" in Rd.columns:
                    Rd["vol_4_z"] = Rd["vol_20_z"]

                cols = ["ticker","weight_pct","reason",
                        "ret_52_z","ret_26_z","ret_4_z",
                        "vol_13_z","vol_4_z","dd_1y_z","cap_hit"]
                cols = [c for c in cols if c in Rd.columns]

                view = Rd[cols].copy()
                if "weight_pct" in view:
                    view["weight_pct"] = view["weight_pct"].round(2)
                    view = view.rename(columns={"weight_pct":"weight (%)"})
                if "cap_hit" in view:
                    view["cap_hit"] = view["cap_hit"].map({True:"(cap)", False:""})

                rename_map = {
                    "ret_52_z":"12m mom z",
                    "ret_26_z":"6m mom z",
                    "ret_4_z":"1m mom z",
                    "vol_13_z":"3m vol z",
                    "vol_4_z":"1m vol z",
                    "dd_1y_z":"1y dd z",
                }
                view = view.rename(columns={k:v for k,v in rename_map.items() if k in view.columns})

                col2.subheader(f"Reasons  @  {dt_reason.date()}")
                col2.dataframe(view)

                # DEV debug: show the exact bullets we will send to the model
                if APP_MODE == "dev" and st.sidebar.checkbox("Show Ollama prompt bullets", value=False):
                    st.code(_dbg_build_bullets(view), language="text")

                # Ollama explanation button (if available)
                if have_ollama():
                    if st.button("Explain top holdings (Ollama)"):
                        txt = explain_with_ollama(view, dt_reason, tag=ship_dir.name)
                        if txt:
                            source = "LLM" if txt.endswith("[[LLM]]") else "Fallback"
                            txt = txt.replace(" [[LLM]]", "").replace(" [[FALLBACK]]", "")
                            st.info(txt)
                            st.caption(f"Explanation source: {source}")
                else:
                    st.caption("(Install & run Ollama, set OLLAMA_HOST / OLLAMA_MODEL to enable explanations.)")
        else:
            col2.info(
                "No reasons found in ship folder. Generate with:\n"
                f"  python -m tools.export_reasons --weights {ship_dir/'weights_rl_policy.csv'} "
                f"--out {ship_dir/'reasons_rl_policy.csv'}"
            )
    else:
        col1.info("Baselines (and RL latest in DEV) are for equity comparison; per-name weights/reasons show only in Frozen bundles.")


# ----------------------- Main -----------------------
def main(cfg_path):
    st.sidebar.title("Navigation")
    if APP_MODE == "dev":
        st.sidebar.caption("Mode: **DEV** (debug controls visible)")
        page = st.sidebar.radio("Go to", ["Advisor", "Data Lineage"])
    else:
        st.sidebar.caption("Mode: **RETAIL** (clean UI)")
        page = st.sidebar.radio("Go to", ["Advisor"])

    if page == "Advisor":
        page_advisor()
    else:
        page_data_lineage()


if __name__ == "__main__":
    cfg_path = "config/project.yaml"
    if "--cfg" in sys.argv:
        idx = sys.argv.index("--cfg")
        if idx + 1 < len(sys.argv):
            cfg_path = sys.argv[idx + 1]
    main(cfg_path)
