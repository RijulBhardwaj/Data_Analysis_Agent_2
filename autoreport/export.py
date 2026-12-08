"""Self-contained HTML and Markdown report export."""
from __future__ import annotations

import base64
import html
import re
from datetime import date

CSS = """body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.5}
h1,h2{border-bottom:1px solid #e1e5ea;padding-bottom:.2rem}table{border-collapse:collapse;margin:.5rem 0;font-size:.9rem}
td,th{border:1px solid #d5dae1;padding:.25rem .6rem;text-align:left}th{background:#f3f5f8}img{max-width:100%;margin:.5rem 0}
.high{color:#b42318;font-weight:600}.medium{color:#b54708;font-weight:600}.info{color:#175cd3;font-weight:600}
.note{color:#52606d;font-size:.85rem}"""


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:,.0f}"
    return str(v)


def _table_html(headers: list[str], rows: list[list]) -> str:
    if not rows:
        return "<p class='note'>None.</p>"
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_fmt(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def _table_md(headers: list[str], rows: list[list]) -> str:
    if not rows:
        return "_None._\n"
    esc = lambda x: _fmt(x).replace("|", "\\|")  # noqa: E731
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
                     + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]) + "\n"


def md_to_html(text: str) -> str:
    """Tiny, safe Markdown subset (headings, bullets, bold, paragraphs) for LLM output."""
    out, in_list = [], False
    inline = lambda s: re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(s))  # noqa: E731
    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        b = re.match(r"^\s*[-*]\s+(.*)", line)
        if in_list and not b:
            out.append("</ul>")
            in_list = False
        if m:
            lvl = min(len(m.group(1)) + 1, 4)
            out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>")
        elif b:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(b.group(1))}</li>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def _sections(stats: dict) -> dict[str, tuple[list[str], list[list]]]:
    ov, q, cols = stats["overview"], stats["quality"], stats["columns"]
    s: dict[str, tuple[list[str], list[list]]] = {}
    s["overview"] = (["Metric", "Value"], [["Rows", f"{ov['rows']:,}"], ["Columns", ov["columns"]],
                     ["Memory (MB)", ov["memory_mb"]], ["Missing cells", f"{ov['missing_cells']:,} ({ov['missing_pct']}%)"],
                     ["Duplicate rows", f"{ov['duplicate_rows']:,} ({ov['duplicate_pct']}%)"]]
                     + [[f"{k} columns", v] for k, v in ov["kind_counts"].items()])
    s["columns"] = (["Column", "Type", "Missing %", "Unique", "Flags"],
                    [[c["name"], c["kind"], c["missing_pct"], c["unique"],
                      ", ".join(f for f, on in (("constant", c["constant"]), ("likely ID", c["likely_id"]),
                                                ("high cardinality", c["high_cardinality"])) if on)] for c in cols])
    s["missing"] = (["Column", "Missing", "%"], [[c["name"], c["missing"], c["pct"]] for c in q["missing_columns"]])
    s["outliers"] = (["Column", "Outliers", "% of values", "IQR fence low", "IQR fence high"],
                     [[c["name"], c["outliers"], c["pct"], c["bounds"][0], c["bounds"][1]] for c in q["outlier_columns"]])
    s["numeric"] = (["Column", "Mean", "Std", "Min", "Median", "Max", "Skew"],
                    [[c["name"], c.get("mean"), c.get("std"), c.get("min"), c.get("median"), c.get("max"), c.get("skew")]
                     for c in cols if c["kind"] == "numeric" and "mean" in c])
    s["pairs"] = (["Column A", "Column B", "Measure", "Strength"],
                  [[p["a"], p["b"], p["measure"], round(p["strength"], 3)] for p in stats["top_relationships"]])
    t = stats.get("target")
    if t and not t.get("error"):
        s["mi"] = (["Feature", "Mutual information"], [[r["feature"], round(r["mi"], 4)] for r in t["mutual_information"]])
        s["pi"] = (["Feature", "Importance", "Std"], [[r["feature"], round(r["importance"], 4), round(r["std"], 4)] for r in t["permutation_importance"]])
        b = t["baseline"]
        rows = [["Model", b["model"]], [f"{b['metric']} (CV mean)", round(b["cv_mean"], 4)], ["CV std", round(b["cv_std"], 4)],
                ["Trivial baseline", round(b["dummy_mean"], 4)], ["Measured by", b["scored_on"]]]
        if "accuracy_mean" in b:
            rows += [["Accuracy (CV mean)", round(b["accuracy_mean"], 4)], ["Majority-class accuracy", round(b["majority_class_accuracy"], 4)]]
        s["baseline"] = (["Item", "Value"], rows)
    return s


def to_html(stats: dict, charts: list[dict], ai_text: str | None = None, ai_label: str = "") -> str:
    ov, sec = stats["overview"], _sections(stats)
    img = lambda key: "".join(  # noqa: E731
        f"<h4>{html.escape(c['title'])}</h4><img alt='{html.escape(c['title'])}' src='data:image/png;base64,{base64.b64encode(c['png']).decode()}'>"
        for c in charts if c["key"] == key)
    t = lambda k: _table_html(*sec[k])  # noqa: E731
    p = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Analysis report: {html.escape(ov['name'])}</title><style>{CSS}</style></head><body>",
         f"<h1>Analysis report: {html.escape(ov['name'])}</h1><p class='note'>Generated {date.today().isoformat()} by Auto Analyst Report. All numbers are computed from the uploaded data.</p>"]
    if ai_text:
        p.append(f"<h2>AI executive summary</h2><p class='note'>{html.escape(ai_label)} Written from the computed statistics only.</p>{md_to_html(ai_text)}")
    p.append("<h2>Key findings</h2><ul>" + "".join(f"<li><span class='{f['severity']}'>{f['severity'].upper()}</span> {html.escape(f['text'])}</li>" for f in stats["findings"]) + "</ul>")
    p.append(f"<h2>Overview</h2>{t('overview')}<h3>Columns</h3>{t('columns')}")
    p.append(f"<h2>Data quality</h2><h3>Missing values</h3>{t('missing')}{img('missing')}<h3>Outliers (IQR rule)</h3>{t('outliers')}")
    p.append(f"<h2>Distributions</h2>{t('numeric')}{img('numeric_dist')}{img('categorical_dist')}")
    p.append(f"<h2>Relationships</h2>{img('corr')}<h3>Top pairwise relationships</h3>{t('pairs')}{img('pairs')}")
    if "mi" in sec:
        tg = stats["target"]
        p.append(f"<h2>Target: {html.escape(tg['name'])} ({tg['task']})</h2><h3>Baseline model</h3>{t('baseline')}"
                 f"<h3>Mutual information</h3>{t('mi')}{img('target_mi')}<h3>Permutation importance</h3><p class='note'>{html.escape(tg['permutation_scored_on'])}</p>{t('pi')}{img('target_pi')}")
    p.append("<h2>Notes</h2><ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in stats["notes"]) + "</ul></body></html>")
    return "\n".join(p)


def to_markdown(stats: dict, ai_text: str | None = None, ai_label: str = "") -> str:
    ov, sec = stats["overview"], _sections(stats)
    m = lambda k: _table_md(*sec[k])  # noqa: E731
    out = [f"# Analysis report: {ov['name']}", "", f"_Generated {date.today().isoformat()} by Auto Analyst Report. Charts are in the HTML export._", ""]
    if ai_text:
        out += ["## AI executive summary", f"_{ai_label} Written from the computed statistics only._", "", ai_text, ""]
    out += ["## Key findings", ""] + [f"- **{f['severity'].upper()}**: {f['text']}" for f in stats["findings"]]
    out += ["", "## Overview", m("overview"), "### Columns", m("columns"), "## Data quality", "### Missing values", m("missing"),
            "### Outliers (IQR rule)", m("outliers"), "## Distributions", m("numeric"), "## Relationships", "### Top pairwise relationships", m("pairs")]
    if "mi" in sec:
        tg = stats["target"]
        out += [f"## Target: {tg['name']} ({tg['task']})", "### Baseline model", m("baseline"), "### Mutual information", m("mi"),
                "### Permutation importance", f"_{tg['permutation_scored_on']}_", "", m("pi")]
    out += ["## Notes", ""] + [f"- {n}" for n in stats["notes"]]
    return "\n".join(out) + "\n"
