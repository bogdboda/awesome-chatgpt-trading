"""Offline: fake tools and a fake model. Checks the pipeline order (strategist brain, then collector backtest + analyst
committee, then judge, then Python rules, then order) and that a failing stage never stops the run."""
import json
from openai_tradingagents import brain, data, desk, judge as judge_mod, stages
from openai_tradingagents.llm import Usage
import tempfile


def _tmp():
    return tempfile.mkdtemp(prefix="ota-test-")

LAWS_OK = {"p_win": 0.55, "thesis": "trend intact after the pullback", "edge": "Buyers defend SMA50. Sellers are late momentum shorts.",
           "other_side": "late momentum shorts covering", "invalidation": "close below SMA50", "paid_risks": ["trend"], "unpaid_risks": [],
           "oos_end": "2026-11-20", "backtest_recent_return": 0.08, "backtest_older_return": 0.10, "embargo_bars": 60,
           "max_lookback_bars": 50, "horizon_bars": 20}

PLAN = {"direction": "long", "horizon": "4 weeks", "thesis": "trend intact", "invalidation": "close below SMA50",
        "strategies": [{"name": "sma_20_50", "rules": "long when SMA20 > SMA50"}], "key_risks": ["earnings"]}


class FakeLLM:
    def __init__(self, verdict, brain_ok=True):
        self.usage, self.verdict, self.brain_ok, self.calls = Usage(), verdict, brain_ok, []

    def ask(self, role, model, system, prompt, json_mode=False, schema=None):
        self.calls.append((role, model, prompt))
        if role == "brain":
            if not self.brain_ok:
                raise RuntimeError("Model gpt-6.3-astra needs billing: insufficient_quota")
            return json.dumps(PLAN)
        return json.dumps(self.verdict)


def _patch(mp, seen):
    bars = [(f"2026-01-{(i % 28) + 1:02d}", 90 + i * .1, 91 + i * .1, 89 + i * .1, 90 + i * .1, 1e7) for i in range(300)]
    mp.setenv("OTA_MAX_DATA_AGE_DAYS", "100000")   # fake bars are dated January
    mp.setattr(data, "daily_bars", lambda s, days=400: bars)

    def vibe(sym, dry_run=False, deep=False, plan="", iters=None, bars=None, source=None):
        seen["vibe_plan"] = plan
        return {"stage": "vibe_trading", "status": "ok", "model": "m", "command": "c", "output": "vibe_trading says hi", "stderr": ""}
    mp.setattr(stages, "vibe_trading", vibe)
    mp.setattr(stages, "committee", lambda sym, dry_run=False: {"stage": "committee", "status": "ok", "model": "m", "command": "c", "output": "committee says hi. BEAR: momentum is stretched, RSI near 70, volume fading on up days, a pullback to SMA50 would cost 4%. PM DECISION: long, size small", "stderr": ""})
    mp.setattr(stages, "trading_agents_raw", lambda q, dry_run=False: {"stage": "TradingAgents", "status": "not available", "model": "m", "command": "", "output": "", "stderr": "no wsl"})
    mp.setattr(stages, "has_aihf_data", lambda: False)
    mp.setattr(judge_mod, "judge", lambda llm, sym, mt, st, mand, dry_run=False: (judge_mod.parse_json(llm.ask("judge", "gpt-6.3-astra", "", judge_mod._prompt(sym, mt, st, mand))), "fake"))
    mp.setattr(desk, "judge", judge_mod.judge)


def test_go_smaller(monkeypatch, tmp_path=None):
    seen = {}
    _patch(monkeypatch, seen)
    llm = FakeLLM({"verdict": "GO", "decision": "long", "entry": 119.9, "stop": 114.9, "target": 132.4, "reasons": ["r"], **LAWS_OK})
    r = desk.run(llm, "TEST", str(_tmp()), capital=10_000)
    assert [c[0] for c in llm.calls] == ["brain", "judge"]                 # strategist first, judge last
    assert "sma_20_50" in seen["vibe_plan"] and "trend intact" in seen["vibe_plan"]   # collector backtests the strategist's plan
    assert abs(r["calc"]["reward_risk"] - 2.5) < 1e-9
    assert r["rules"]["verdict"] == "GO SMALLER" and abs(r["calc"]["position_pct_capital"] - 20) < 1e-6  # 24% cut to 20% cap
    assert r["final"] == "GO SMALLER" and r["order"]["side"] == "buy"
    assert abs(r["order"]["target_1"] - 124.9) < 1e-9 and r["order"]["target_2"] == 132.4   # T1 at 1R, T2 = the judge's target
    judge_prompt = llm.calls[1][2]
    assert "committee says hi" in judge_prompt and "vibe_trading says hi" in judge_prompt and "HARD RULES" in judge_prompt
    md = desk.report_md(r, llm.usage.table())
    assert md.index("Strategist's thesis") < md.index("What each system said")
    assert "Research and paper trading by default. Live trading only when you enable it. Not financial advice." in md


def test_strategist_fails_default_plan(monkeypatch):
    seen = {}
    _patch(monkeypatch, seen)
    llm = FakeLLM({"verdict": "NO-GO", "decision": "no trade", "reasons": ["r"]}, brain_ok=False)
    r = desk.run(llm, "TEST", str(_tmp()), capital=10_000)
    assert r["stages"][0]["status"].startswith("failed") and "billing" in r["stages"][0]["stderr"]
    assert brain.DEFAULT_PLAN["source"] in seen["vibe_plan"]                # collector still runs, on the default plan
    assert r["final"] == "NO-GO" and r["judge_engine"] == "fake"           # judge still ran


def test_rules_override_model(monkeypatch):
    _patch(monkeypatch, {})
    llm = FakeLLM({"verdict": "GO", "decision": "long", "entry": 119.9, "stop": 119.5, "target": 130, "reasons": ["r"], **LAWS_OK})
    r = desk.run(llm, "TEST", str(_tmp()), capital=10_000)
    assert r["final"] == "NO-GO" and r["order"] is None   # stop 0.4 away < 0.5 ATR: rules win over the model's GO


def test_fast_mode_one_analyst_call(monkeypatch):
    seen = {}
    _patch(monkeypatch, seen)
    called = {"swarm": False}
    monkeypatch.setattr(stages, "committee", lambda sym, dry_run=False: called.__setitem__("swarm", True) or {})
    llm = FakeLLM({"verdict": "NO-GO", "decision": "no trade", "reasons": ["r"]})
    r = desk.run(llm, "TEST", str(_tmp()), capital=10_000, fast=True)
    assert not called["swarm"]                                              # no 4-agent swarm in --fast
    assert [c[0] for c in llm.calls] == ["brain", "committee (one call)", "judge"]
    assert "vibe_trading says hi" in llm.calls[1][2] and "trend intact" in llm.calls[1][2]   # debate sees pack + plan


def test_target2_fallback_when_judge_gives_none():
    v = desk.add_targets({"decision": "short", "entry": 100.0, "stop": 104.0})
    assert v["target_1"] == 96.0 and v["target_2"] == 90.0 and v["target"] == 90.0   # 2.5R fallback, rules check Target 2


def test_tradingview_script_has_the_levels(monkeypatch):
    from openai_tradingagents import pine
    _patch(monkeypatch, {})
    llm = FakeLLM({"verdict": "GO", "decision": "long", "entry": 119.9, "stop": 114.9, "target": 132.4, "reasons": ["r"], **LAWS_OK})
    r = desk.run(llm, "TEST", str(_tmp()), capital=10_000)
    p = pine.write(r, _tmp(), "20260101-0000")
    s = p.read_text(encoding="utf-8")
    assert s.startswith("//@version=6") and 'indicator("OpenAI TradingAgents"' in s
    for v in ('input.float(119.9, "Entry")', 'input.float(114.9, "Stop")', 'input.float(124.9, "Target 1")', 'input.float(132.4, "Target 2")',
              'input.string("long", "Side"', 'input.string("GO SMALLER", "Verdict"', "trend intact"):
        assert v in s, v
    assert "{{" not in s


def test_tradingview_script_dry_run_and_template():
    from pathlib import Path
    from openai_tradingagents import pine
    s = pine.render(pine.from_run({"symbol": "BTC-USD", "final": "NO-GO", "judge": {"verdict": "NO-GO", "decision": "no trade"}, "stages": [], "order": None}))
    assert 'input.string("none", "Side"' in s and 'input.string("NO-GO", "Verdict"' in s and "{{" not in s
    assert (Path(pine.__file__).parent / "pine_template.pine").read_text(encoding="utf-8") == pine.generic()


def test_null_optional_fields_count_as_missing(monkeypatch):
    _patch(monkeypatch, {})
    llm = FakeLLM({"verdict": "GO", "decision": "long", "entry": 119.9, "stop": 114.9, "target": None, "reasons": None, **LAWS_OK})
    r = desk.run(llm, "TEST", str(_tmp()), capital=10_000)
    assert "target" not in r["judge"] or r["judge"]["target"] is not None   # null target dropped, 2.5R fallback used
    assert r["judge"]["target_2"] == 119.9 + 2.5 * 5.0
    desk.report_md(r, llm.usage.table())


def test_only_maps_ta_to_brain_and_rejects_unknown(monkeypatch):
    import pytest
    assert desk.stage_names(["ta", " Vibe "]) == ["brain", "vibe"]
    assert desk.stage_names(None) is None
    with pytest.raises(SystemExit) as e:
        desk.stage_names(["vibe", "judge"])
    assert "judge" in str(e.value) and "brain, vibe, committee, aihf" in str(e.value)
    _patch(monkeypatch, {})
    llm = FakeLLM({"verdict": "NO-GO", "decision": "no trade", "reasons": ["r"]})
    r = desk.run(llm, "TEST", str(_tmp()), capital=10_000, only=["ta"])
    assert [c[0] for c in llm.calls] == ["brain", "judge"]                 # ta runs the strategist (brain) stage
    assert len(r["stages"]) == 1                                            # no Vibe-Trading or committee stage


def test_offline_dry_run_labels_synthetic_data(monkeypatch, tmp_path):
    from openai_tradingagents.llm import OpenAIClient

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(data, "daily_bars", offline)
    result = desk.run(OpenAIClient(dry_run=True), "MU", tmp_path, dry_run=True)
    assert "SYNTHETIC" in result["metrics_txt"]
    for ext in ("md", "json"):
        pack = next(tmp_path.glob(f"*-datapack.{ext}")).read_text()
        assert "SYNTHETIC" in pack and "Yahoo Finance" not in pack
