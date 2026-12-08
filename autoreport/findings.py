"""Rule-based findings generated from the computed statistics (no LLM)."""
from __future__ import annotations


def make_findings(stats: dict) -> list[dict]:
    """Return [{severity: high|medium|info, text: str}] sorted by severity."""
    out: list[dict] = []
    ov, q = stats["overview"], stats["quality"]

    def add(sev: str, text: str) -> None:
        out.append({"severity": sev, "text": text})

    add("info", f"The dataset has {ov['rows']:,} rows and {ov['columns']} columns "
                f"({', '.join(f'{v} {k}' for k, v in ov['kind_counts'].items())}).")
    if ov.get("source_rows", ov["rows"]) > ov["rows"]:
        add("medium", f"The file has {ov['source_rows']:,} rows; this report is computed on a uniform random sample of "
                      f"{ov['rows']:,} rows (counts such as duplicates and outliers refer to the sample).")
    if ov["rows"] < 100:
        add("medium", f"Only {ov['rows']} rows: statistics and any model below will be unstable.")
    if ov["missing_pct"] > 0:
        sev = "high" if ov["missing_pct"] > 20 else "medium" if ov["missing_pct"] > 5 else "info"
        add(sev, f"{ov['missing_pct']}% of all cells are missing.")
    for c in q["missing_columns"][:5]:
        if c["pct"] >= 5:
            add("high" if c["pct"] >= 30 else "medium", f"Column '{c['name']}' is {c['pct']}% missing ({c['missing']:,} rows).")
    if q["duplicate_rows"]:
        add("medium", f"{q['duplicate_rows']:,} fully duplicated rows ({ov['duplicate_pct']}%); consider de-duplicating.")
    for c in q["outlier_columns"][:5]:
        if c["pct"] >= 1:
            add("medium" if c["pct"] >= 5 else "info", f"'{c['name']}' has {c['outliers']:,} IQR outliers ({c['pct']}% of non-missing values).")
    if q["constant_columns"]:
        add("medium", "Constant columns carry no information: " + ", ".join(f"'{c}'" for c in q["constant_columns"]) + ".")
    if q["likely_id_columns"]:
        add("info", "Likely identifier columns (unique per row; excluded from relationships): " + ", ".join(f"'{c}'" for c in q["likely_id_columns"]) + ".")
    if q["high_cardinality_columns"]:
        add("info", "High-cardinality categorical columns (excluded from relationships): " + ", ".join(f"'{c}'" for c in q["high_cardinality_columns"]) + ".")
    for c in stats["columns"]:
        if c["kind"] == "numeric" and abs(c.get("skew", 0)) >= 1.5 and not c["likely_id"]:
            add("info", f"'{c['name']}' is strongly skewed (skewness {c['skew']:.2f}); consider a log transform or medians.")
        if c["kind"] in ("categorical", "boolean") and c.get("top_values") and c["top_values"][0]["pct"] >= 90 and not c["constant"]:
            add("info", f"'{c['name']}' is dominated by one value ('{c['top_values'][0]['value']}', {c['top_values'][0]['pct']}%).")
    for c in stats["columns"]:
        if c["kind"] == "datetime" and c.get("span_days") is not None:
            add("info", f"Date column '{c['name']}' spans {c['span_days']:,} days ({c['min'][:10]} to {c['max'][:10]}).")
    for p in stats["top_relationships"][:3]:
        if p["strength"] >= 0.3:
            add("info", f"Notable relationship: '{p['a']}' and '{p['b']}' ({p['measure']} = {p['strength']:.2f}).")
    if stats["correlation"]:
        cols, mat = stats["correlation"]["columns"], stats["correlation"]["matrix"]
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if mat[i][j] is not None and abs(mat[i][j]) >= 0.9:
                    add("medium", f"'{cols[i]}' and '{cols[j]}' are almost collinear (Pearson r = {mat[i][j]:.2f}).")
    t = stats.get("target")
    if t:
        if t.get("error"):
            add("medium", f"Target '{t['name']}': {t['error']}")
        else:
            if t["task"] == "classification":
                cb = t["class_balance"]
                if cb and cb[-1]["pct"] < 10 and len(cb) > 1:
                    add("medium", f"Target '{t['name']}' is imbalanced: smallest shown class '{cb[-1]['value']}' is {cb[-1]['pct']}% of rows.")
            top = [r for r in t["permutation_importance"] if r["importance"] > 0][:3]
            if top:
                add("info", f"Top drivers of '{t['name']}' (permutation importance): " + ", ".join(f"'{r['feature']}'" for r in top) + ".")
            b = t["baseline"]
            if b["cv_mean"] - b["dummy_mean"] < 0.02:
                add("medium", f"The baseline model barely beats a trivial one ({b['metric']} {b['cv_mean']:.3f} vs {b['dummy_mean']:.3f}, {b['scored_on']}); available columns carry little signal.")
            else:
                add("info", f"Baseline {b['model']} reaches {b['metric']} {b['cv_mean']:.3f} (trivial baseline {b['dummy_mean']:.3f}), measured by {b['scored_on']}.")
    order = {"high": 0, "medium": 1, "info": 2}
    out.sort(key=lambda f: order[f["severity"]])
    return out
