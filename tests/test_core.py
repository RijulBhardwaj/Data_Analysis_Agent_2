import json

import numpy as np
import pandas as pd
import pytest

from autoreport import llm
from autoreport.charts import make_charts
from autoreport.export import md_to_html, to_html, to_markdown
from autoreport.loading import LoadError, load_bytes, load_sample
from autoreport.profile import build_stats, correlation_ratio, cramers_v, prepare


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(1)
    n = 400
    x = rng.normal(size=n)
    d = pd.DataFrame({
        "row_id": range(1, n + 1),
        "when": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
        "x": x, "x2": x * 2 + rng.normal(scale=0.01, size=n),
        "grp": rng.choice(["a", "b", "c"], n),
        "const": "same",
        "y": (x + rng.normal(scale=0.3, size=n) > 0).astype(int),
    })
    d.loc[:39, "x"] = np.nan
    d.loc[0, "x2"] = 500.0
    return pd.concat([d, d.iloc[:5]], ignore_index=True)


def test_prepare_detects_kinds(df):
    _, k = prepare(df)
    assert k["when"] == "datetime" and k["x"] == "numeric" and k["grp"] == "categorical" and k["y"] == "boolean"


def test_prepare_numeric_strings():
    d = pd.DataFrame({"a": ["1,000", "2", "3", "4"], "b": list("wxyz")})
    _, k = prepare(d)
    assert k["a"] == "numeric"


def test_stats_quality(df):
    s = build_stats(df, None, "t")
    q = s["quality"]
    assert q["duplicate_rows"] == 5
    assert "const" in q["constant_columns"] and "row_id" in q["likely_id_columns"]
    assert "when" in q["likely_date_columns"]
    assert q["missing_columns"][0]["name"] == "x" and q["missing_columns"][0]["missing"] == 45
    assert any(o["name"] == "x2" for o in q["outlier_columns"])
    json.dumps(s)  # serializable


def test_relationships_find_collinear(df):
    s = build_stats(df)
    top = s["top_relationships"][0]
    assert {top["a"], top["b"]} == {"x", "x2"} and top["strength"] > 0.95
    assert any("collinear" in f["text"] for f in s["findings"])


def test_cramers_and_eta():
    a = pd.Series(list("aabbaabb") * 20)
    assert cramers_v(a, a) > 0.9
    rng = np.random.default_rng(0)
    assert cramers_v(a, pd.Series(rng.choice(list("xy"), len(a)))) < 0.2
    cat = pd.Series(["u"] * 50 + ["v"] * 50)
    num = pd.Series([0.0] * 50 + [10.0] * 50)
    assert correlation_ratio(cat, num) == pytest.approx(1.0)


def test_target_classification(df):
    s = build_stats(df, "y")
    t = s["target"]
    assert t["task"] == "classification"
    assert t["baseline"]["cv_mean"] > t["baseline"]["dummy_mean"] + 0.1
    assert t["permutation_importance"][0]["feature"] in ("x", "x2")
    assert "row_id" not in t["features"] and "const" not in t["features"]


def test_target_regression(df):
    s = build_stats(df, "x2")
    assert s["target"]["task"] == "regression" and s["target"]["baseline"]["metric"] == "R2"


def test_target_constant_error(df):
    s = build_stats(df, "const")
    assert "error" in s["target"]


def test_bad_target(df):
    with pytest.raises(ValueError):
        build_stats(df, "nope")


def test_exports(df):
    s = build_stats(df, "y")
    ch = make_charts(df, s)
    assert {"missing", "numeric_dist", "corr", "target_pi"} <= {c["key"] for c in ch}
    h = to_html(s, ch, "## Executive summary\n- **bold** <script>x</script>", "Test.")
    assert h.count("data:image/png;base64,") == len(ch) and "<script>x" not in h and "&lt;script&gt;" in h
    assert "http://" not in h.replace("http://www.w3.org", "") and "src='http" not in h
    md = to_markdown(s, "## Executive summary\nhi", "Test.")
    assert md.startswith("# Analysis report") and "## Key findings" in md and "Executive summary" in md


def test_md_to_html_escapes():
    assert "<b>b</b>" in md_to_html("- **b**") and "<script>" not in md_to_html("<script>")


def test_loading(tmp_path):
    d = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert len(load_bytes(d.to_csv(index=False).encode(), "f.csv")) == 3
    p = tmp_path / "f.xlsx"
    d.to_excel(p, index=False)
    assert list(load_bytes(p.read_bytes(), "f.xlsx").columns) == ["a", "b"]
    with pytest.raises(LoadError):
        load_bytes(b"x", "f.pdf")
    with pytest.raises(LoadError):
        load_bytes(b"a\n1\n", "f.csv")
    assert load_sample().shape[1] == 10


def test_llm_prompt_has_no_raw_rows_and_is_mocked(monkeypatch):
    d = load_sample()
    s = build_stats(d, "churned", "n")
    system, user = llm.build_prompt(s)
    assert "C100000" not in user and "customer_id" in user  # id values never appear
    seen = {}

    def fake(provider, key, model, sys_, usr):
        seen.update(provider=provider, model=model, user=usr)
        return "  ## Executive summary\nok  "

    monkeypatch.setattr(llm, "_call", fake)
    assert llm.summarize(s, "Anthropic", "k", "claude-sonnet-5-5") == "## Executive summary\nok"
    assert seen["user"] == user and seen["model"] == "claude-sonnet-5-5"
    with pytest.raises(ValueError):
        llm.summarize(s, "Anthropic", "", "m")
