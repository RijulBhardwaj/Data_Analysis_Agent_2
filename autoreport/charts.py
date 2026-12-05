"""Matplotlib charts rendered to PNG bytes (shared by the app and the HTML export)."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .profile import prepare  # noqa: E402

BLUE, GREY, RED = "#2f6fdb", "#9aa4b2", "#d1453b"
MAX_DIST = 12


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _barh(labels, values, title, xlabel, color=BLUE):
    fig, ax = plt.subplots(figsize=(7, max(2.2, 0.38 * len(labels) + 1)))
    ax.barh(list(labels)[::-1], list(values)[::-1], color=color)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig


def make_charts(df: pd.DataFrame, stats: dict) -> list[dict]:
    """Return [{key, section, title, png}] in report order."""
    d, kinds = prepare(df)
    charts: list[dict] = []

    def add(key, section, title, fig):
        charts.append({"key": key, "section": section, "title": title, "png": _png(fig)})

    mc = stats["quality"]["missing_columns"][:15]
    if mc:
        add("missing", "quality", "Missing values by column (% of rows)",
            _barh([c["name"] for c in mc], [c["pct"] for c in mc], "Missing values by column", "% missing", RED))

    cols = {c["name"]: c for c in stats["columns"]}
    nums = [c for c in cols.values() if c["kind"] == "numeric" and not c["constant"] and not c["likely_id"]][:MAX_DIST]
    if nums:
        k = len(nums)
        ncol = min(3, k)
        nrow = int(np.ceil(k / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.5 * nrow), squeeze=False)
        for ax, c in zip(axes.ravel(), nums, strict=False):
            v = d[c["name"]].dropna().astype(float)
            ax.hist(v, bins=min(30, max(5, int(np.sqrt(len(v))))), color=BLUE)
            ax.set_title(c["name"], fontsize=9, loc="left")
            ax.tick_params(labelsize=7)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        for ax in axes.ravel()[k:]:
            ax.axis("off")
        fig.tight_layout()
        add("numeric_dist", "distributions", "Numeric distributions", fig)

    cats = [c for c in cols.values() if c["kind"] in ("categorical", "boolean") and not c["constant"]
            and not c["likely_id"] and c.get("top_values")][:MAX_DIST]
    if cats:
        k = len(cats)
        ncol = min(2, k)
        nrow = int(np.ceil(k / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 2.3 * nrow), squeeze=False)
        for ax, c in zip(axes.ravel(), cats, strict=False):
            tv = c["top_values"][:6]
            ax.barh([t["value"][:22] for t in tv][::-1], [t["pct"] for t in tv][::-1], color=BLUE)
            ax.set_title(f"{c['name']} (% of rows, top {len(tv)})", fontsize=9, loc="left")
            ax.tick_params(labelsize=7)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        for ax in axes.ravel()[k:]:
            ax.axis("off")
        fig.tight_layout()
        add("categorical_dist", "distributions", "Categorical distributions", fig)

    corr = stats["correlation"]
    if corr:
        names, m = corr["columns"], np.array([[np.nan if x is None else x for x in r] for r in corr["matrix"]])
        n = len(names)
        fig, ax = plt.subplots(figsize=(min(9, 1 + 0.7 * n), min(8, 0.8 + 0.6 * n)))
        im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(n), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(n), names, fontsize=8)
        if n <= 12:
            for i in range(n):
                for j in range(n):
                    if np.isfinite(m[i, j]):
                        ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
        ax.set_title("Correlation matrix (numeric columns)", loc="left", fontsize=11)
        add("corr", "relationships", "Correlation matrix", fig)

    pairs = stats["top_relationships"][:10]
    if pairs:
        add("pairs", "relationships", "Top pairwise relationships",
            _barh([f"{p['a']} - {p['b']}" for p in pairs], [p["strength"] for p in pairs],
                  "Strongest pairwise relationships", "strength (0-1; measure differs by column types, see table)"))

    t = stats.get("target")
    if t and not t.get("error"):
        mi = t["mutual_information"][:12]
        add("target_mi", "target", "Mutual information with target",
            _barh([r["feature"] for r in mi], [r["mi"] for r in mi], f"Mutual information with '{t['name']}'", "MI (nats), on all non-missing target rows"))
        pi = t["permutation_importance"][:12]
        add("target_pi", "target", "Permutation importance",
            _barh([r["feature"] for r in pi], [r["importance"] for r in pi], f"Permutation importance for '{t['name']}'",
                  t["permutation_scored_on"]))
    return charts
