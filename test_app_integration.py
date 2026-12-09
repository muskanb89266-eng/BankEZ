"""Streamlit AppTest integration tests verifying UI rendering and end-to-end interactions."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_boots_and_loads_sample_dataset_on_overview():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert any("BankShield" in t.value for t in at.title)

    # Load sample dataset from Overview
    at.button(key="overview_load_sample_btn").click().run()
    assert not at.exception
    assert at.session_state["raw_df"] is not None
    assert len(at.session_state["raw_df"]) == 1500
    assert at.metric[0].value == "1,500"
