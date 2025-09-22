from pathlib import Path
import pandas as pd

def load_features(base: Path):
    pq = base / "features.parquet"
    csv = base / "features.csv"
    if pq.exists():
        return pd.read_parquet(pq)
    elif csv.exists():
        df = pd.read_csv(csv)
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index(["date","ticker"]).sort_index()
    raise AssertionError("No features file found. Expected features.parquet or features.csv")

def test_features_schema():
    base = Path(__file__).resolve().parents[1] / "features"
    df = load_features(base)
    assert list(df.columns) == ["ret_20","ret_120","vol_20","dd_1y"], "Feature columns mismatch"
    assert df.index.names == ["date","ticker"], "Index must be MultiIndex (date,ticker)"
    assert df.notna().all().all(), "NaNs present in features after warmup"
