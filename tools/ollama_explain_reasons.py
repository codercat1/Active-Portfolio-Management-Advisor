# tools/ollama_explain_reasons.py
from __future__ import annotations
import argparse, subprocess
from pathlib import Path
import pandas as pd
import textwrap

def pick_date(df: pd.DataFrame, date_arg: str):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if date_arg.lower() == "latest":
        d = df["date"].max()
    else:
        d = pd.to_datetime(date_arg)
    day = df[df["date"] == d].copy()
    return d, day

def call_ollama(model: str, prompt: str) -> str:
    try:
        res = subprocess.run(
            ["ollama", "run", model, "-p", prompt],
            capture_output=True, text=True, check=True, timeout=180
        )
        return res.stdout.strip()
    except FileNotFoundError:
        raise SystemExit("Ollama not found. Install it and run `ollama pull llama3` first.")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"Ollama error: {e.stderr or e.stdout}")
    except subprocess.TimeoutExpired:
        return "(timeout from local model)"

def build_prompt(tic: str, row: pd.Series, style: str) -> str:
    fields = []
    for c in ["ret_52_z","ret_26_z","ret_4_z","vol_13_z","vol_4_z","dd_1y_z"]:
        if c in row and pd.notna(row[c]):
            fields.append(f"{c}={row[c]:+.1f}σ")
    feat_line = ", ".join(fields) if fields else "no z-scores available"
    reason = str(row.get("reason","")).strip()
    weight = row.get("weight_pct", None)
    wtxt = f"Target weight ~{weight:.2f}%." if pd.notna(weight) else ""

    if style == "retail":
        tone = "Explain in simple, calm, retail-friendly English."
    elif style == "advisor":
        tone = "Explain like a professional advisor would, concise and factual."
    else:
        tone = "Keep it concise (2–3 sentences)."

    prompt = f"""
    You are an investment assistant. Explain briefly why the portfolio is overweight **{tic}** this month.

    Signals (z-scores, cross-sectional):
    {feat_line}

    Raw notes: {reason or '(none)'}.
    {wtxt}

    Rules:
    - {tone}
    - Do not give financial advice or guarantees.
    - Avoid jargon; if you must mention momentum or volatility, define it briefly.
    - Output only 1 short paragraph (no bullets).
    """
    return textwrap.dedent(prompt).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reasons", default="artifacts/reasons_rl_policy.csv",
                    help="CSV from tools/export_reasons.py")
    ap.add_argument("--model", default="llama3", help="Ollama model name")
    ap.add_argument("--date", default="latest", help="'latest' or YYYY-MM-DD")
    ap.add_argument("--limit", type=int, default=15, help="Top K tickers by weight")
    ap.add_argument("--out", default="artifacts/explanations_llm.csv")
    ap.add_argument("--style", default="retail", choices=["retail","advisor","plain"])
    args = ap.parse_args()

    path = Path(args.reasons)
    if not path.exists():
        raise SystemExit(f"Reasons CSV not found: {path}. Run tools/export_reasons first.")

    df = pd.read_csv(path, parse_dates=["date"])
    if df.empty:
        raise SystemExit("Reasons file is empty.")

    d, day = pick_date(df, args.date)
    if day.empty:
        raise SystemExit(f"No rows for {d.date()} in {path}")

    # sort by weight_pct if present
    if "weight_pct" in day.columns:
        day = day.sort_values("weight_pct", ascending=False)
    elif "weight" in day.columns:
        day = day.sort_values("weight", ascending=False)
    day = day.head(args.limit)

    rows = []
    for _, r in day.iterrows():
        tic = r["ticker"]
        prompt = build_prompt(tic, r, args.style)
        text = call_ollama(args.model, prompt)
        rows.append({
            "date": d.date(),
            "ticker": tic,
            "weight_pct": float(r.get("weight_pct", float("nan"))),
            "reason": r.get("reason",""),
            "explanation": text
        })
        print(f"[ok] {tic}")

    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    # also emit a markdown version for reports
    md = out_csv.with_suffix(".md")
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# LLM Explanations — {d.date()}\n\n")
        for r in rows:
            wtxt = f" ({r['weight_pct']:.2f}%)" if not pd.isna(r["weight_pct"]) else ""
            f.write(f"## {r['ticker']}{wtxt}\n\n{r['explanation']}\n\n")
    print("Saved:", out_csv, "and", md)

if __name__ == "__main__":
    main()
