from datetime import datetime, timedelta, timezone

import pytest

import evidence
import research


def bars(n):
    today = datetime.now(timezone.utc).date()
    return [((today - timedelta(days=i)).isoformat(), 100, 110, 95, 105, 500)
            for i in reversed(range(n))]


def test_reject_stale(monkeypatch):
    monkeypatch.setattr(research.data, "daily_bars", lambda _: bars(400)[:-10])
    with pytest.raises(ValueError):
        research.prices("MU")


def test_reject_duplicate(monkeypatch):
    series = bars(400)
    monkeypatch.setattr(research.data, "daily_bars", lambda _: series + series[-1:])
    with pytest.raises(ValueError):
        research.prices("MU")


def test_score_uses_only_completed_bars():
    rows = bars(7)
    call = {"created": rows[0][0], "up": True}
    assert evidence.baseline([call], rows, rows[5][0])["resolved"] == 0
    result = evidence.baseline([call, call], rows, rows[-1][0])
    assert result["resolved"] == result["hits"] == 1


def test_missing_provider(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("unreachable")
    monkeypatch.setattr(evidence.data, "_get", unavailable)
    assert evidence.optional(evidence.news, "MU") is None
    assert evidence.optional(evidence.options, "MU", 100) is None
    assert evidence.optional(evidence.earnings, "NVDA") is None


def test_ballots():
    assert set(research.BALLOTS) == {p.stem for p in research.Path(".codex/agents").glob("*.toml")}
    for choices in research.BALLOTS.values():
        assert set(choices) <= research.QUESTIONS.keys()


def test_first_expiry(monkeypatch):
    rows = [{"expirygroup": "First"}]
    for strike in ("50", "90"):
        rows.append(dict(expirygroup="", strike=strike, c_Bid="1", c_Ask="2", p_Bid="1", p_Ask="2"))
    rows.append({"expirygroup": "Second"})
    monkeypatch.setattr(evidence.data, "_get", lambda *a, **k: {
        "data": {"lastTrade": "delayed", "table": {"rows": rows}}})
    assert evidence.options("MU", 89)["strike"] == 90
