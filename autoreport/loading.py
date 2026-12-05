"""Loading uploaded files (CSV / XLSX) into a DataFrame."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

MAX_ROWS = 200_000
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "synthetic_customers.csv"


class LoadError(ValueError):
    """Raised with a user-readable message when a file cannot be loaded."""


def _sniff_sep(head: bytes) -> str:
    text = head.decode("utf-8", errors="replace")
    try:
        return csv.Sniffer().sniff(text, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _read_csv_sampled(data: bytes) -> pd.DataFrame:
    """Read a CSV in chunks; keep a uniform random sample of ~MAX_ROWS rows and the true row count.

    Memory stays bounded for 1M+ row files: only the sample is concatenated.
    """
    sep = _sniff_sep(data[:65536])
    est_rows = max(data.count(b"\n"), 1)
    frac = min(1.0, 1.1 * MAX_ROWS / est_rows)
    for enc in ("utf-8", "latin-1"):
        parts, total = [], 0
        try:
            for chunk in pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc, chunksize=100_000):
                total += len(chunk)
                parts.append(chunk if frac >= 1.0 else chunk.sample(frac=frac, random_state=len(parts)))
            break
        except UnicodeDecodeError:
            continue
    if not parts:
        raise LoadError("The file has no data rows.")
    df = pd.concat(parts, ignore_index=True)
    df.attrs["total_rows"] = total
    return df


def load_bytes(data: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    try:
        if name.endswith((".xlsx", ".xlsm")):
            df = pd.read_excel(io.BytesIO(data), engine="openpyxl")
        elif name.endswith((".csv", ".txt")):
            df = _read_csv_sampled(data)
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
    total = int(df.attrs.get("total_rows", len(df)))
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=0).sort_index()
    df.attrs["total_rows"] = total
    return df


def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)
