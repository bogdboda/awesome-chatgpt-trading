"""Keep test-created KILL files separate from the operator's safety switch."""
import pytest


@pytest.fixture(autouse=True)
def isolated_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
