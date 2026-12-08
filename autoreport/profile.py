"""Compute the full statistics report for a DataFrame (no LLM involved)."""
from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

MAX_PAIR_COLS = 30
MAX_ROWS_ANALYSIS = 20_000
_DATE_RE = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")
_ID_NAME_RE = re.compile(r"(^|[_\s-])(id|uuid|guid|key)$|^id[_\s-]|(?<=[a-z])Id$", re.IGNORECASE)


def _py(o: Any) -> Any:
    """Make nested structures JSON-serializable."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not np.isfinite(f) else round(f, 6)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return o


# ----------------------------------------------------------------- typing
def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Coerce string columns that are really dates/numbers; return (df, kinds).

    kinds: numeric | boolean | datetime | categorical | text
    """
    out = df.copy()
    kinds: dict[str, str] = {}
    for c in out.columns:
        s = out[c]
        if pd.api.types.is_bool_dtype(s):
            kinds[c] = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(s):
            kinds[c] = "datetime"
        elif pd.api.types.is_numeric_dtype(s):
            kinds[c] = "boolean" if s.nunique(dropna=True) == 2 else "numeric"
        else:
            nn = s.dropna().astype(str)
            if nn.empty:
                kinds[c] = "categorical"
                continue
            samp = nn.head(300)
            if samp.map(lambda v: bool(_DATE_RE.match(v))).mean() >= 0.9:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(s, errors="coerce", format="mixed")
                if parsed.notna().sum() >= 0.9 * len(nn):
                    out[c] = parsed
                    kinds[c] = "datetime"
                    continue
            num = pd.to_numeric(nn.str.replace(",", "", regex=False), errors="coerce")
            if num.notna().mean() >= 0.98:
                out[c] = pd.to_numeric(s.astype("string").str.replace(",", "", regex=False), errors="coerce")
                kinds[c] = "boolean" if out[c].nunique() == 2 else "numeric"
                continue
            nunq = nn.nunique()
            if nn.str.len().mean() > 40 and nunq / len(nn) > 0.5:
                kinds[c] = "text"
            elif nunq == 2:
                kinds[c] = "boolean"
            else:
                kinds[c] = "categorical"
    return out, kinds


def _is_id(name: str, s: pd.Series, kind: str) -> bool:
    n = s.notna().sum()
    if n < 20:
        return False
    ratio = s.nunique() / n
    if ratio < 0.98:
        return False
    if kind in ("categorical", "text"):
        return True
    if kind == "numeric":
        vals = s.dropna()
        if bool((vals % 1 == 0).all()):
            return bool(_ID_NAME_RE.search(name)) or bool(vals.is_monotonic_increasing and vals.diff().dropna().eq(1).all())
    return False


# ----------------------------------------------------------------- per column
def _column_profile(name: str, s: pd.Series, kind: str) -> dict:
    n = len(s)
    miss = int(s.isna().sum())
    nunq = int(s.nunique(dropna=True))
    p: dict[str, Any] = {
        "name": name, "kind": kind, "dtype": str(s.dtype), "missing": miss,
        "missing_pct": round(100 * miss / n, 2) if n else 0.0, "unique": nunq,
    }
    p["constant"] = nunq <= 1
    p["likely_id"] = _is_id(name, s, kind)
    p["high_cardinality"] = bool(kind == "categorical" and not p["likely_id"] and (nunq > 50 or (n >= 50 and nunq / n > 0.5)))
    if kind == "numeric":
        v = s.dropna().astype(float)
        if len(v):
            q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((v < lo) | (v > hi)).sum()) if iqr > 0 else 0
            p.update(
                mean=v.mean(), std=v.std(), min=v.min(), q1=q1, median=med, q3=q3, max=v.max(),
                skew=float(v.skew()) if len(v) > 2 and v.std() > 0 else 0.0,
                outliers=n_out, outlier_pct=round(100 * n_out / len(v), 2),
                outlier_bounds=[lo, hi],
            )
    elif kind in ("categorical", "boolean"):
        vc = s.dropna().astype(str).value_counts()
        tot = max(int(vc.sum()), 1)
        p["top_values"] = [{"value": str(k), "count": int(c), "pct": round(100 * c / tot, 2)} for k, c in vc.head(8).items()]
    elif kind == "datetime":
        v = s.dropna()
        if len(v):
            p.update(min=v.min().isoformat(), max=v.max().isoformat(), span_days=int((v.max() - v.min()).days))
    return p


# ----------------------------------------------------------------- relationships
def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramer's V between two categorical series."""
    ct = pd.crosstab(a, b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    phi2 = chi2 / n
    r, k = ct.shape
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    d = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / d)) if d > 0 else 0.0


def correlation_ratio(cat: pd.Series, num: pd.Series) -> float:
    """eta: share of numeric variance explained by categories (0..1)."""
    g = num.groupby(cat)
    ss_between = (g.count() * (g.mean() - num.mean()) ** 2).sum()
    ss_total = ((num - num.mean()) ** 2).sum()
    return float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0


def _relationships(df: pd.DataFrame, kinds: dict[str, str], cols: list[str]) -> tuple[dict, list[dict]]:
    cols = cols[:MAX_PAIR_COLS]
    num = [c for c in cols if kinds[c] == "numeric"]
    cat = [c for c in cols if kinds[c] in ("categorical", "boolean")]
    corr: dict = {}
    if len(num) >= 2:
        m = df[num].corr(method="pearson")
        corr = {"columns": num, "matrix": m.values.tolist()}
    pairs: list[dict] = []
    if len(num) >= 2:
        sp = df[num].corr(method="spearman")
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                v = sp.loc[a, b]
                if np.isfinite(v):
                    pairs.append({"a": a, "b": b, "measure": "Spearman |rho|", "strength": abs(float(v)), "signed": float(v)})
    for i, a in enumerate(cat):
        for b in cat[i + 1:]:
            sub = df[[a, b]].dropna()
            if len(sub) > 5:
                pairs.append({"a": a, "b": b, "measure": "Cramer's V", "strength": cramers_v(sub[a].astype(str), sub[b].astype(str))})
    for a in cat:
        for b in num:
            sub = df[[a, b]].dropna()
            if len(sub) > 5:
                pairs.append({"a": a, "b": b, "measure": "Correlation ratio (eta)", "strength": correlation_ratio(sub[a].astype(str), sub[b].astype(float))})
    pairs.sort(key=lambda d: -d["strength"])
    return corr, pairs[:15]


# ----------------------------------------------------------------- main
def build_stats(df: pd.DataFrame, target: str | None = None, name: str = "dataset") -> dict:
    """Return a JSON-serializable dict of every statistic in the report."""
    source_rows = int(df.attrs.get("total_rows", len(df)))
    df, kinds = prepare(df)
    n, m = df.shape
    cols = [_column_profile(c, df[c], kinds[c]) for c in df.columns]
    {c["name"]: c for c in cols}
    dup = int(df.duplicated().sum())
    total_cells = n * m
    miss_cells = int(df.isna().sum().sum())
    overview = {
        "name": name, "rows": n, "columns": m,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 3),
        "kind_counts": {k: sum(1 for v in kinds.values() if v == k) for k in sorted(set(kinds.values()))},
        "missing_cells": miss_cells, "missing_pct": round(100 * miss_cells / total_cells, 2) if total_cells else 0.0,
        "duplicate_rows": dup, "duplicate_pct": round(100 * dup / n, 2) if n else 0.0,
        "source_rows": max(source_rows, n),
    }
    quality = {
        "missing_columns": [{"name": c["name"], "missing": c["missing"], "pct": c["missing_pct"]} for c in sorted(cols, key=lambda c: -c["missing_pct"]) if c["missing"]],
        "outlier_columns": [{"name": c["name"], "outliers": c["outliers"], "pct": c["outlier_pct"], "bounds": c["outlier_bounds"]} for c in sorted((c for c in cols if c.get("outliers")), key=lambda c: -c["outlier_pct"])],
        "constant_columns": [c["name"] for c in cols if c["constant"]],
        "high_cardinality_columns": [c["name"] for c in cols if c["high_cardinality"]],
        "likely_id_columns": [c["name"] for c in cols if c["likely_id"]],
        "likely_date_columns": [c["name"] for c in cols if c["kind"] == "datetime"],
        "duplicate_rows": dup,
    }
    analysis_cols = [c["name"] for c in cols if c["kind"] in ("numeric", "categorical", "boolean")
                     and not c["constant"] and not c["likely_id"] and not c["high_cardinality"]]
    ad = df.sample(MAX_ROWS_ANALYSIS, random_state=0) if n > MAX_ROWS_ANALYSIS else df
    corr, pairs = _relationships(ad, kinds, analysis_cols)
    stats: dict[str, Any] = {
        "overview": overview, "columns": cols, "quality": quality,
        "correlation": corr, "top_relationships": pairs,
        "notes": [f"Relationships computed on up to {MAX_ROWS_ANALYSIS:,} rows and {MAX_PAIR_COLS} columns; ID, constant, text, date and high-cardinality columns are excluded."],
        "target": None,
    }
    if target:
        if target not in df.columns:
            raise ValueError(f"Target column {target!r} not found")
        from .target import analyze_target
        stats["target"] = analyze_target(df, kinds, target, analysis_cols)
    from .findings import make_findings
    stats["findings"] = make_findings(stats)
    return _py(stats)
