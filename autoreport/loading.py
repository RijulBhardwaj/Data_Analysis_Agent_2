"""Loading uploaded files (CSV / XLSX) into a DataFrame."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

MAX_ROWS = 200_000
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "synthetic_customers.csv"


class LoadError(ValueError):
    """Raised with a user-readable message when a file cannot be loaded."""


def load_bytes(data: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    try:
        if name.endswith((".xlsx", ".xlsm")):
            df = pd.read_excel(io.BytesIO(data), engine="openpyxl")
        elif name.endswith((".csv", ".txt")):
            try:
                df = pd.read_csv(io.BytesIO(data), sep=None, engine="python")
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding="latin-1")
        else:
            raise LoadError("Unsupported file type. Upload a .csv or .xlsx file.")
    except LoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        raise LoadError(f"Could not read {filename}: {exc}") from exc
    if df.shape[1] < 2 or len(df) < 2:
        raise LoadError("The file needs at least 2 rows and 2 columns.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise LoadError("Duplicate column names found; rename them and re-upload.")
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=0).sort_index()
    return df


def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)
