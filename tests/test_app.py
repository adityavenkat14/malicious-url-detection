"""Headless Streamlit test of the app (requires at least one trained checkpoint; skipped otherwise)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _has_ckpt():
    d = ROOT / "models" / "checkpoints"
    return d.exists() and any((p / "model.pt").exists() or (p / "model.joblib").exists() for p in d.iterdir())


def _app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def _card_html(at) -> str:
    return "\n".join(m.value for m in at.markdown if 'class="verdict' in m.value)


@pytest.mark.skipif(not _has_ckpt(), reason="no trained checkpoints yet")
def test_app_renders_and_scores_single_url():
    at = _app()
    assert any("not** a guarantee" in w.value for w in at.warning)  # disclaimer is shown
    at.text_input[0].input("http://login-verify-account.example.test/update.php?id=1").run()
    assert not at.exception, at.exception
    df = at.dataframe[0].value
    assert len(df) >= 1 and set(df["prediction"]) <= {"malicious", "benign"}
    assert ((df["score"] >= 0) & (df["score"] <= 1)).all()
    # exactly one model is marked as the final answer, and it is listed first
    assert list(df[""]).count("★ final") == 1 and df[""].iloc[0] == "★ final"
    card = _card_html(at)
    assert "Final answer" in card and ("MALICIOUS" in card or "BENIGN" in card)


@pytest.mark.skipif(not _has_ckpt(), reason="no trained checkpoints yet")
def test_app_gives_no_verdict_for_invalid_input():
    at = _app()
    at.text_input[0].input("not a url at all").run()
    assert not at.exception, at.exception
    assert "NOT A VALID URL" in _card_html(at)
    assert set(at.dataframe[0].value["prediction"]) == {"invalid input"}
