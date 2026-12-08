"""Distribution drift between two datasets (reference vs current): PSI, KS, chi-square."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from .profile import _py, prepare

PSI_MEDIUM, PSI_HIGH = 0.1, 0.25
ALPHA = 0.01
MAX_CATS = 20
_EPS = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index from two proportion vectors (each sums to ~1)."""
    e = np.clip(np.asarray(expected, float), _EPS, None)
    a = np.clip(np.asarray(actual, float), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_drift(ref: pd.Series, cur: pd.Series, bins: int = 10) -> dict:
    r, c = ref.dropna().astype(float), cur.dropna().astype(float)
    if len(r) < 2 or len(c) < 2:
        return {"error": "too few non-missing values"}
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant reference
        edges = np.array([-np.inf, float(r.iloc[0]), np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    pr = np.histogram(r, edges)[0] / len(r)
    pc = np.histogram(c, edges)[0] / len(c)
    ks = ks_2samp(r, c)
    return {"test": "KS", "psi": psi(pr, pc), "statistic": float(ks.statistic), "p_value": float(ks.pvalue),
            "ref_mean": float(r.mean()), "cur_mean": float(c.mean()),
            "ref_median": float(r.median()), "cur_median": float(c.median())}


def categorical_drift(ref: pd.Series, cur: pd.Series) -> dict:
    r, c = ref.dropna().astype(str), cur.dropna().astype(str)
    if len(r) < 2 or len(c) < 2:
        return {"error": "too few non-missing values"}
    top = list(r.value_counts().head(MAX_CATS).index)
    rc = r.where(r.isin(top), "(other)").value_counts()
    cc = c.where(c.isin(top), "(other)").value_counts()
    cats = sorted(set(rc.index) | set(cc.index))
    ro = np.array([rc.get(k, 0) for k in cats], float)
    co = np.array([cc.get(k, 0) for k in cats], float)
    new_cats = sorted(set(c.unique()) - set(r.unique()))
    out = {"test": "chi-square", "psi": psi(ro / ro.sum(), co / co.sum()), "new_categories": new_cats[:10],
           "n_new_categories": len(new_cats)}
    table = np.vstack([ro, co])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] >= 2:
        chi2, p, _, _ = chi2_contingency(table)
        out.update(statistic=float(chi2), p_value=float(p))
    else:
        out.update(statistic=0.0, p_value=1.0)
    shifts = sorted(((k, 100 * (co[i] / co.sum() - ro[i] / ro.sum())) for i, k in enumerate(cats)),
                    key=lambda t: -abs(t[1]))
    out["top_shift"] = {"value": shifts[0][0], "pct_points": round(shifts[0][1], 2)}
    return out


def _level(psi_v: float, p: float | None) -> str:
    if psi_v >= PSI_HIGH:
        return "high"
    if psi_v >= PSI_MEDIUM or (p is not None and p < ALPHA and psi_v >= 0.05):
        return "medium"
    return "stable"


def compare(ref: pd.DataFrame, cur: pd.DataFrame, ref_name: str = "reference", cur_name: str = "current") -> dict:
    """Return a JSON-serializable drift report. Columns are matched by name."""
    common = [c for c in ref.columns if c in cur.columns]
    if not common:
        raise ValueError("The two files share no column names.")
    both = pd.concat([ref[common].assign(__src=0), cur[common].assign(__src=1)], ignore_index=True)
    both, kinds = prepare(both)
    a, b = both[both["__src"] == 0], both[both["__src"] == 1]
    rows = []
    for col in common:
        if col == "__src":
            continue
        k = kinds[col]
        row = {"column": col, "kind": k, "missing_ref_pct": round(100 * a[col].isna().mean(), 2),
               "missing_cur_pct": round(100 * b[col].isna().mean(), 2)}
        if k in ("numeric",):
            d = numeric_drift(a[col], b[col])
        elif k in ("categorical", "boolean"):
            d = categorical_drift(a[col], b[col])
        else:
            d = {"error": f"{k} columns are not tested"}
        row.update(d)
        row["level"] = "skipped" if "error" in d else _level(d["psi"], d.get("p_value"))
        rows.append(row)
    rows.sort(key=lambda r: -(r.get("psi") or -1))
    rep = {"ref_name": ref_name, "cur_name": cur_name, "ref_rows": len(a), "cur_rows": len(b),
           "columns": rows, "only_in_ref": [c for c in ref.columns if c not in cur.columns],
           "only_in_cur": [c for c in cur.columns if c not in ref.columns],
           "thresholds": {"psi_medium": PSI_MEDIUM, "psi_high": PSI_HIGH, "alpha": ALPHA}}
    rep["findings"] = drift_findings(rep)
    return _py(rep)


def drift_findings(rep: dict) -> list[dict]:
    out: list[dict] = []
    tested = [r for r in rep["columns"] if r["level"] != "skipped"]
    drifted = [r for r in tested if r["level"] != "stable"]
    out.append({"severity": "high" if any(r["level"] == "high" for r in drifted) else
                "medium" if drifted else "info",
                "text": f"{len(drifted)} of {len(tested)} comparable columns show drift "
                        f"(PSI >= {PSI_MEDIUM}). {rep['ref_name']}: {rep['ref_rows']:,} rows; "
                        f"{rep['cur_name']}: {rep['cur_rows']:,} rows."})
    for c in rep["only_in_ref"]:
        out.append({"severity": "high", "text": f"Column '{c}' is missing from {rep['cur_name']}."})
    for c in rep["only_in_cur"]:
        out.append({"severity": "medium", "text": f"Column '{c}' is new in {rep['cur_name']}."})
    for r in drifted[:10]:
        if r["kind"] == "numeric":
            detail = f"mean {r['ref_mean']:.4g} -> {r['cur_mean']:.4g}, KS = {r['statistic']:.3f} (p = {r['p_value']:.2g})"
        else:
            ts = r["top_shift"]
            detail = f"'{ts['value']}' moved {ts['pct_points']:+.1f} pct points, chi-square p = {r['p_value']:.2g}"
            if r["n_new_categories"]:
                detail += f"; {r['n_new_categories']} new categories"
        out.append({"severity": r["level"], "text": f"'{r['column']}' drifted: PSI = {r['psi']:.3f}; {detail}."})
    for r in tested:
        d = abs(r["missing_cur_pct"] - r["missing_ref_pct"])
        if d >= 5:
            out.append({"severity": "medium", "text": f"'{r['column']}' missing rate changed "
                        f"{r['missing_ref_pct']}% -> {r['missing_cur_pct']}% (drift tests ignore this)."})
    if any(r["level"] == "stable" and r.get("p_value", 1) < ALPHA for r in tested):
        out.append({"severity": "info", "text": "Some columns are statistically significant but practically small "
                    "(PSI below 0.1); with large samples tiny shifts reach p < 0.01."})
    order = {"high": 0, "medium": 1, "info": 2}
    return sorted(out, key=lambda f: order[f["severity"]])
