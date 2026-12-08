from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def _run():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def test_boots_with_sample():
    at = _run()
    assert not at.exception
    assert any("SYNTHETIC" in m.value for m in at.markdown)


def test_generate_report_and_tabs():
    at = _run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.tabs) == 9
    assert any("churned" in f.value for f in at.markdown)  # target findings rendered


def test_ai_tab_without_key_degrades():
    at = _run()
    at.button[0].click().run()
    assert any("API key" in i.value for i in at.info)


def test_ai_tab_with_key_mocked(monkeypatch):
    from autoreport import llm
    monkeypatch.setattr(llm, "_call", lambda *a, **k: "## Executive summary\nMOCKED SUMMARY")
    at = _run()
    at.text_input[0].set_value("sk-test").run()
    at.button[0].click().run()
    btn = [b for b in at.button if b.label == "Write executive summary"][0]
    btn.click().run()
    assert not at.exception
    assert any("MOCKED SUMMARY" in m.value for m in at.markdown)


def test_target_none_general_report():
    at = _run()
    [s for s in at.selectbox if s.label.startswith("Target")][0].set_value("(none: general report)")
    at.button[0].click().run()
    assert not at.exception
    assert any("Pick a target" in i.value for i in at.info)


def test_rules_tab_and_model_field_editable():
    at = _run()
    at.button[0].click().run()
    assert not at.exception
    model_box = [t for t in at.text_input if t.label == "Model"][0]
    model_box.set_value("my-custom-model").run()
    assert [t for t in at.text_input if t.label == "Model"][0].value == "my-custom-model"


def test_drift_section_present_and_disabled_without_files():
    at = _run()
    run = [b for b in at.button if b.label == "Run drift report"][0]
    assert run.disabled
