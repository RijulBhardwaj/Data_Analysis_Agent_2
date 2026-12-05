"""Infer data-quality rules from a dataset; validate other data; export pandera / Great Expectations."""
from __future__ import annotations

import json

import pandas as pd

from .profile import prepare

MAX_ALLOWED = 20


def infer_rules(df: pd.DataFrame) -> list[dict]:
    """One rule dict per column, learned from df (assumed to be 'good' data)."""
    df, kinds = prepare(df)
    rules = []
    for c in df.columns:
        s, k = df[c], kinds[c]
        r: dict = {"column": c, "kind": k, "nullable": bool(s.isna().any()),
                   "unique": bool(k in ("categorical", "text", "numeric") and s.notna().all()
                                  and s.nunique() == len(s) and len(s) >= 20
                                  and (k != "numeric" or bool((s % 1 == 0).all())))}
        nn = s.dropna()
        if k == "numeric" and len(nn):
            r.update(min=float(nn.min()), max=float(nn.max()), integer=bool((nn % 1 == 0).all()))
        elif k in ("categorical", "boolean") and 0 < nn.nunique() <= MAX_ALLOWED:
            vals = pd.Series(nn.unique()).astype(object).tolist()
            r["allowed"] = sorted(vals, key=str)
        r["max_null_pct"] = round(float(100 * s.isna().mean()), 2)
        rules.append(r)
    return rules


def validate(df: pd.DataFrame, rules: list[dict]) -> list[dict]:
    """Check df against rules; return violations [{column, rule, count}]."""
    out = []
    for r in rules:
        c = r["column"]
        if c not in df.columns:
            out.append({"column": c, "rule": "column present", "count": 1})
            continue
        s = df[c]
        if not r["nullable"] and s.isna().any():
            out.append({"column": c, "rule": "not null", "count": int(s.isna().sum())})
        if r["kind"] == "numeric":
            v = pd.to_numeric(s, errors="coerce")
            bad_type = int((v.isna() & s.notna()).sum())
            if bad_type:
                out.append({"column": c, "rule": "numeric", "count": bad_type})
            if "min" in r:
                n = int(((v < r["min"]) | (v > r["max"])).sum())
                if n:
                    out.append({"column": c, "rule": f"between {r['min']:g} and {r['max']:g}", "count": n})
        if "allowed" in r:
            n = int((s.notna() & ~s.isin(r["allowed"])).sum())
            if n:
                out.append({"column": c, "rule": "value in allowed set", "count": n})
        if r["unique"] and s.dropna().duplicated().any():
            out.append({"column": c, "rule": "unique", "count": int(s.dropna().duplicated().sum())})
    return out


def to_pandera(rules: list[dict]) -> str:
    """Python source defining `schema` (pandera DataFrameSchema)."""
    lines = ["import pandera.pandas as pa", "", "schema = pa.DataFrameSchema({"]
    for r in rules:
        checks = []
        if r["kind"] == "numeric":
            dt = "int" if r.get("integer") else "float"
            if "min" in r:
                checks.append(f"pa.Check.in_range({r['min']!r}, {r['max']!r})")
        elif r["kind"] == "boolean" and "allowed" not in r:
            dt = "object"
        else:
            dt = "object"
        if r["kind"] == "datetime":
            dt = "datetime64[ns]"
        if "allowed" in r:
            checks.append(f"pa.Check.isin({r['allowed']!r})")
        extra = ", unique=True" if r["unique"] else ""
        if r["kind"] == "numeric":
            dt = "float" if r["nullable"] else dt
        lines.append(f"    {r['column']!r}: pa.Column({dt}, checks=[{', '.join(checks)}], "
                     f"nullable={r['nullable']}{extra}, coerce=True),")
    lines += ["}, strict=False)", ""]
    return "\n".join(lines)


def to_great_expectations(rules: list[dict], suite_name: str = "auto_analyst_suite") -> str:
    """Great Expectations expectation-suite JSON (classic expectation_type / kwargs layout)."""
    exps = []
    for r in rules:
        c = r["column"]
        exps.append({"expectation_type": "expect_column_to_exist", "kwargs": {"column": c}})
        if not r["nullable"]:
            exps.append({"expectation_type": "expect_column_values_to_not_be_null", "kwargs": {"column": c}})
        if "min" in r:
            exps.append({"expectation_type": "expect_column_values_to_be_between",
                         "kwargs": {"column": c, "min_value": r["min"], "max_value": r["max"]}})
        if "allowed" in r:
            exps.append({"expectation_type": "expect_column_values_to_be_in_set",
                         "kwargs": {"column": c, "value_set": r["allowed"]}})
        if r["unique"]:
            exps.append({"expectation_type": "expect_column_values_to_be_unique", "kwargs": {"column": c}})
    return json.dumps({"expectation_suite_name": suite_name, "expectations": exps, "meta": {
        "note": "Inferred from one dataset by Auto Analyst Report; review before enforcing."}}, indent=2)
