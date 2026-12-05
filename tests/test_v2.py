import ast
import io
import json

import numpy as np
import pandas as pd
import pytest

from autoreport import drift, llm, rules
from autoreport.loading import MAX_ROWS, load_bytes
from autoreport.profile import build_stats


def _frames(shift=True, n=3000):
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"x": rng.normal(0, 1, n), "y": rng.normal(5, 1, n),
                      "c": rng.choice(["a", "b", "c"], n, p=[.5, .3, .2])})
    b = pd.DataFrame({"x": rng.normal(1.0 if shift else 0, 1, n), "y": rng.normal(5, 1, n),
                      "c": rng.choice(["a", "b", "c"], n, p=[.2, .3, .5] if shift else [.5, .3, .2])})
    return a, b


def test_psi_identical_is_zero():
    p = np.array([.5, .3, .2])
    assert drift.psi(p, p) == pytest.approx(0, abs=1e-9)
    assert drift.psi(p, np.array([.2, .3, .5])) > 0.25


def test_drift_detects_shift_and_stable():
    a, b = _frames(True)
    rep = drift.compare(a, b)
    lv = {r["column"]: r["level"] for r in rep["columns"]}
    assert lv["x"] == "high" and lv["c"] == "high" and lv["y"] == "stable"
    assert rep["columns"][0]["psi"] >= rep["columns"][-1]["psi"]
    assert any("'x' drifted" in f["text"] for f in rep["findings"])
    a, b = _frames(False)
    assert all(r["level"] == "stable" for r in drift.compare(a, b)["columns"])


def test_drift_schema_changes_and_no_common():
    a, b = _frames()
    rep = drift.compare(a, b.rename(columns={"y": "z"}))
    assert rep["only_in_ref"] == ["y"] and rep["only_in_cur"] == ["z"]
    with pytest.raises(ValueError):
        drift.compare(a[["x"]], b[["y"]])


def test_rules_roundtrip_and_exports():
    df = pd.DataFrame({"id": range(1, 61), "age": [20 + i % 40 for i in range(60)],
                       "grade": ["a", "b", "c"] * 20, "note": [None, "x"] * 30})
    rl = rules.infer_rules(df)
    assert rules.validate(df, rl) == []
    bad = df.copy()
    bad.loc[0, "age"] = 500
    bad.loc[1, "grade"] = "z"
    bad.loc[2, "id"] = None
    got = {(v["column"], v["rule"].split(" ")[0]) for v in rules.validate(bad, rl)}
    assert ("age", "between") in got and ("grade", "value") in got and ("id", "not") in got
    ast.parse(rules.to_pandera(rl))
    suite = json.loads(rules.to_great_expectations(rl))
    kinds = {e["expectation_type"] for e in suite["expectations"]}
    assert {"expect_column_to_exist", "expect_column_values_to_be_in_set",
            "expect_column_values_to_be_between", "expect_column_values_to_be_unique"} <= kinds


def test_pandera_schema_executes():
    pa = pytest.importorskip("pandera.pandas")
    df = pd.DataFrame({"age": [20 + i % 40 for i in range(60)], "grade": ["a", "b", "c"] * 20})
    ns: dict = {}
    exec(rules.to_pandera(rules.infer_rules(df)), ns)  # noqa: S102  # nosec B102 - own generated code
    ns["schema"].validate(df)
    with pytest.raises(pa.errors.SchemaError):
        ns["schema"].validate(df.assign(age=999))


def test_large_csv_is_sampled_with_true_count():
    n = MAX_ROWS * 3 + 17
    csv = pd.DataFrame({"a": np.arange(n), "b": np.arange(n) % 7}).to_csv(index=False).encode()
    df = load_bytes(csv, "big.csv")
    assert df.attrs["total_rows"] == n
    assert MAX_ROWS * 0.9 <= len(df) <= MAX_ROWS
    s = build_stats(df.head(500).assign(), name="x")
    assert s["overview"]["rows"] == 500
    stats = build_stats(df, name="big")
    assert stats["overview"]["source_rows"] == n
    assert any("uniform random sample" in f["text"] for f in stats["findings"])


def test_semicolon_csv_and_latin1():
    data = "a;b\n1;é\n2;x\n3;y\n".encode("latin-1")
    df = load_bytes(data, "t.csv")
    assert list(df.columns) == ["a", "b"] and len(df) == 3
    assert io  # keep import


def test_openai_defaults_and_not_found_error(monkeypatch):
    assert llm.PROVIDERS["OpenAI"]["default"] == "gpt-6.2-astra"

    class NotFoundError(Exception):
        status_code = 404

    def boom(*a, **k):
        raise NotFoundError("no such model")
    monkeypatch.setattr(llm, "_call_raw", boom)
    with pytest.raises(llm.LLMError, match="not available to your OpenAI key"):
        llm._call("OpenAI", "k", "gpt-nope", "s", "u")
