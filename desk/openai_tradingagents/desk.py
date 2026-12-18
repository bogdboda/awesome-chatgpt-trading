"""One command, proven open-source trading repos, OpenAI models with GPT-6.3 Astra as the brain, one verdict.

openai-tradingagents AAPL:
  1. strategist (GPT-6.3 Astra, the brain): thesis + test plan
  2. collector: Vibe-Trading backtests the plan   3. analyst: investment committee (+ ai-hedge-fund when set up)
  4. judge (GPT-6.3 Astra, OpenAI Agents SDK): final GO / GO SMALLER / NO-GO with levels
  then hard Python rules and trading laws, then a target position (entry, stop, Target 1 at 1R, Target 2)
  for the optional Alpaca PAPER order (or the gated live order, off by default).
"""
import json
import os
from datetime import datetime, timezone

from pathlib import Path

from . import brain, data, laws, rules, stages
from .rules import env
from .judge import SCHEMA as JUDGE_SCHEMA, judge
from .roles import model_for


def add_targets(v, fallback_rr=2.5):
    """Two targets from the judge's levels: Target 1 at 1R, Target 2 = the judge's target (or 2.5R if it gave none).
    The reward:risk rule then checks Target 2."""
    try:
        e, s = float(v["entry"]), float(v["stop"])
    except (KeyError, TypeError, ValueError):
        return v
    if v.get("decision") not in ("long", "short") or e == s:
        return v
    sg, r = (1 if v["decision"] == "long" else -1), abs(e - s)
    try:
        t2 = float(v["target"])
    except (KeyError, TypeError, ValueError):
        t2 = e + sg * fallback_rr * r
    v["target_1"], v["target_2"], v["target"] = round(e + sg * r, 6), t2, t2
    return v


def sizing(plan, m, capital):
    """Position size and reward:risk computed in Python from the judge's levels."""
    try:
        e, s, t = float(plan["entry"]), float(plan["stop"]), float(plan["target"])
    except (KeyError, TypeError, ValueError):
        return {}
    risk_usd = capital * rules.mandate()["max_risk_pct"] / 100
    per_unit = abs(e - s)
    if not per_unit:
        return {}
    qty = risk_usd / per_unit
    return {"risk_usd": risk_usd, "risk_per_unit": per_unit, "quantity": qty, "position_usd": qty * e,
            "position_pct_capital": qty * e / capital * 100, "reward_risk": abs(t - e) / per_unit,
            "stop_in_atr": per_unit / m["atr14"] if m.get("atr14") else None, "entry_vs_last_pct": (e / m["last_close"] - 1) * 100}


def data_pack(sym, mtxt, vibe, out_dir, stamp, plan_txt="", source="Yahoo Finance"):
    """One pack for every later stage: Python metrics (Yahoo, as-of date inside) + Vibe-Trading's output. Saved as JSON and Markdown."""
    pack = {"symbol": sym, "strategist_plan": plan_txt, "python_metrics": {"source": f"{source}, computed by openai-tradingagents", "text": mtxt},
            "vibe_trading": {"model": vibe.get("model"), "status": vibe["status"], "output": vibe["output"]}}
    md = f"# Data pack {sym}\n\n## Strategist plan\n{plan_txt}\n\n## Python metrics ({source})\n```\n{mtxt}\n```\n\n## Vibe-Trading ({vibe.get('model')}, {vibe['status']})\n{vibe['output'] or '(no output)'}\n"
    out = Path(out_dir)
    (out / f"{sym}-{stamp}-datapack.json").write_text(json.dumps(pack, indent=1), encoding="utf-8")
    (out / f"{sym}-{stamp}-datapack.md").write_text(md, encoding="utf-8")
    return md


DEBATE = """You are an investment committee in one pass: a bull advocate, a bear advocate, a risk officer and a
portfolio manager. Asset: {sym}. Debate the lead analyst's thesis against the data pack. Use only numbers in the pack.
Write: BULL (3 points), BEAR (3 points), RISK (3 points with numbers), PM DECISION (long / short / no trade, size
small / normal / none, and why). The risk officer must answer: who is on the other side of this trade and why,
which risks are we paid for and which are not, and what happens if price gaps through the stop. Under 400 words.

LEAD ANALYST PLAN
{plan}

DATA PACK
{pack}"""


def analyst_debate(llm, sym, plan_txt, pack, dry_run=False):
    """--fast: one analyst call instead of Vibe-Trading's 4-agent committee."""
    model = model_for("analyst")
    try:
        text = llm.ask("committee (one call)", model, "You run a buy-side investment committee.",
                       DEBATE.format(sym=sym, plan=plan_txt, pack=pack[:16_000]))
        return {"stage": "Investment committee (one analyst call)", "status": "ok", "model": model, "command": "", "output": text, "stderr": ""}
    except Exception as e:
        return {"stage": "Investment committee (one analyst call)", "status": "failed", "model": model, "command": "", "output": "", "stderr": str(e)[:600]}


def synthetic_bars(n=400, start=100.0, seed=7):
    """Deterministic fake daily bars for --dry-run when price data is unreachable. Never used outside a dry run."""
    import random
    from datetime import date, timedelta
    rnd, px, out, d = random.Random(seed), start, [], date(2025, 1, 1)
    for _ in range(n):
        o = px
        px = max(1.0, px * (1 + rnd.gauss(0.0004, 0.015)))
        hi, lo = max(o, px) * (1 + abs(rnd.gauss(0, 0.005))), min(o, px) * (1 - abs(rnd.gauss(0, 0.005)))
        out.append((d.isoformat(), o, hi, lo, px, 1_000_000.0))
        d += timedelta(days=1)
    return out


STAGES = ("brain", "vibe", "committee", "aihf")
STAGE_ALIASES = {"ta": "brain"}  # older docs called the strategist stage "ta" (TradingAgents)


def stage_names(only):
    """Clean a --only list: trim, lowercase, map aliases. An unknown name stops the run with the valid names."""
    if not only:
        return None
    names = [STAGE_ALIASES.get(x.strip().lower(), x.strip().lower()) for x in only if x.strip()]
    bad = [x for x in names if x not in STAGES]
    if bad:
        raise SystemExit(f"Unknown stage for --only: {', '.join(bad)}. Valid stages: {', '.join(STAGES)} (ta = brain).")
    return names or None


def run(llm, sym, out_dir, capital=10_000, dry_run=False, only=None, deep=False, fast=False):
    only = stage_names(only)
    sym = sym.upper()
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    try:
        history = data.daily_bars(sym, days=1300)  # about 5 years for Vibe's walk-forward windows
        bars = history[-400:]  # the desk's own metrics use the last 400 bars
    except (OSError, ValueError, KeyError, IndexError, SystemExit) as e:
        if not dry_run:
            raise
        # dry run only: no network needed (CI, offline). Clearly fake prices, never used for a real verdict.
        print(f"Price data unreachable ({type(e).__name__}); dry run continues on synthetic bars.")
        bars = history = synthetic_bars()
        synthetic = True
    else:
        synthetic = False
    m = data.metrics(bars)
    source = "Binance spot" if data.is_crypto(sym) else "Yahoo Finance"
    mtxt = data.fmt_metrics(m)
    if synthetic:
        source = "SYNTHETIC (dry run)"
        mtxt = f"{source} — no market data\n{mtxt}"
    todo = only or ["brain", "vibe", "committee"] + (["aihf"] if stages.has_aihf_data() else [])
    st = []
    # 1. the strategist (GPT-6.3 Astra) is the brain and runs first: thesis + test plan
    if "brain" in todo:
        span = (f"\nBacktest history available: {len(history)} daily bars, {history[0][0]} to {history[-1][0]}. "
                "Fit every train, test, embargo and walk-forward window inside this history.")
        plan, brain_stage = brain.think(llm, sym, mtxt + span, dry_run)
        st.append(brain_stage)
    else:
        plan = dict(brain.DEFAULT_PLAN)
    ptxt = brain.plan_text(plan)
    # 2. the collector's Vibe-Trading run backtests the plan, 3. the analyst committee debates, at the same time
    from concurrent.futures import ThreadPoolExecutor
    iters = env("VIBE_MAX_ITER_FAST", "4") if fast else None  # OTA_VIBE_MAX_ITER_FAST (old: GD_VIBE_MAX_ITER_FAST)
    with ThreadPoolExecutor(2) as ex:
        # Vibe gets the desk's own bars as a CSV (its own history download often stalls); never the synthetic ones
        f_vibe = ex.submit(stages.vibe_trading, sym, dry_run, deep, ptxt, iters,
                           None if synthetic else history, source) if "vibe" in todo else None
        f_com = ex.submit(stages.committee, sym, dry_run) if "committee" in todo and not fast else None
        vibe = f_vibe.result() if f_vibe else {"stage": "Vibe-Trading", "status": "not run", "output": "", "model": ""}
        com = f_com.result() if f_com else None
    if "vibe" in todo:
        st.append(vibe)
    pack_md = data_pack(sym, mtxt, vibe, out_dir, stamp, ptxt, source)
    if com:
        st.append(com)
    if fast and "committee" in todo:
        st.append(analyst_debate(llm, sym, ptxt, pack_md, dry_run))
    if "aihf" in todo:
        st.append(stages.ai_hedge_fund(sym, out_dir, dry_run))
    mand = rules.mandate()
    try:
        verdict, engine = judge(llm, sym, mtxt, st, mand, dry_run)
    except Exception as e:
        verdict, engine = {"verdict": "NO-GO", "decision": "no trade", "reasons": [f"judge failed: {str(e)[:300]}"]}, "failed"
    # limits are frozen: keep only the fields the judge is allowed to return (no limit or kill-switch fields).
    # Strict OpenAI schemas return optional fields as null: drop them, so null counts as missing everywhere below.
    verdict = {k: x for k, x in verdict.items() if k in JUDGE_SCHEMA["properties"] and x is not None}
    verdict = add_targets(verdict)
    calc = sizing(verdict, m, capital)
    rv, rreasons, factor = rules.check(verdict, calc, capital)
    if calc and factor < 1:
        for k in ("quantity", "position_usd", "position_pct_capital"):
            calc[k] *= factor
    final = rules.combine(rv, verdict.get("verdict") or "NO-GO")
    com_txt = next((s["output"] for s in st if "ommittee" in s["stage"] and s["status"] == "ok" and s.get("output")), None)
    hist = None
    try:
        from . import score
        if (Path(out_dir) / "journal.csv").exists():
            hist = score.history(score.resolve_all(Path(out_dir) / "journal.csv", data.daily_bars))
    except Exception:
        hist = None
    lv, lres, lfactor, lnums = laws.check(verdict, calc, m, capital, sym, committee_text=com_txt,
                                          plan_direction=plan.get("direction"), backtest_text=vibe.get("output", ""), history=hist)
    if calc and lfactor < 1:
        for k in ("quantity", "position_usd", "position_pct_capital"):
            calc[k] *= lfactor
    final = laws.combine(final, lv)
    order = None
    if final in ("GO", "GO SMALLER") and calc:
        order = {"symbol": sym, "side": "buy" if verdict["decision"] == "long" else "sell", "qty": round(calc["quantity"], 6),
                 "entry": float(verdict["entry"]), "stop": float(verdict["stop"]), "target_1": verdict["target_1"], "target_2": verdict["target_2"],
                 "target": verdict["target_2"], "verdict": final}
    return {"plan_txt": ptxt, "symbol": sym, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "metrics_txt": mtxt,
            "stages": st, "judge": verdict, "judge_engine": engine, "calc": calc,
            "rules": {"verdict": rv, "reasons": rreasons, "size_factor": factor},
            "laws": {"verdict": lv, "results": lres, "size_factor": lfactor, "numbers": lnums}, "final": final, "order": order}


def laws_table(r):
    rows = (r.get("laws") or {}).get("results") or []
    if not rows:
        return "- (not checked)"
    icon = {"pass": "pass", "cut": "SIZE CUT", "fail": "FAIL"}
    return "\n".join(f"- {icon[x['status']]} · {x['name']}: {x['detail']} ({x['source']})" for x in rows)


def report_md(r, usage_table):
    b = lambda xs: "\n".join(f"- {x}" for x in (xs or [])) or "- (none)"
    j = r["judge"]
    calc = "\n".join(f"- {k.replace('_', ' ')}: {v:,.2f}" for k, v in r["calc"].items() if isinstance(v, (int, float))) or "- no complete levels"
    sec = []
    for s in r["stages"]:
        sec.append(f"""### {s['stage']} · {s.get('model', '')} · {s['status']}
Command: `{s['command'] or '(not run)'}`

```
{(s['output'] or s.get('stderr') or '(no output)')[:6000]}
```""")
    return f"""# {r['symbol']} · openai-tradingagents

{r['generated']}. {FOOTER}

## Final verdict: **{r['final']}**
Hard rules (Python): **{r['rules']['verdict']}**
{b(r['rules']['reasons'])}

Trading laws (Python): **{(r.get('laws') or {}).get('verdict', 'n/a')}**
{laws_table(r)}

Judge ({model_for('judge')}, {r['judge_engine']}): **{j.get('verdict', 'n/a')}**, {j.get('decision', 'n/a')} · entry {j.get('entry')} · stop {j.get('stop')} · Target 1 {j.get('target_1')} · Target 2 {j.get('target_2')}
{b(j.get('reasons'))}

Where the systems disagree:
{b(j.get('conflicts'))}

Computed in Python:
{calc}

## Target position (input for `--paper`)
```
{json.dumps(r['order'], indent=1) if r['order'] else 'none: verdict is ' + r['final']}
```

## Strategist's thesis and test plan
{r['plan_txt']}

## What each system said (in pipeline order)
""" + "\n\n".join(sec) + f"""

## Price metrics (Python)
```
{r['metrics_txt']}
```

## Cost
{tool_cost_table(r['stages'])}

Direct OpenAI calls by openai-tradingagents:
{usage_table}

{price_line()}

{FOOTER}
"""


FOOTER = "Research and paper trading by default. Live trading only when you enable it. Not financial advice."


def price_line():
    """List prices of the models the roles use now. On the Codex backend (ChatGPT login) calls use the plan, not these prices."""
    from .roles import ROLES, price_for
    seen = {}
    for role in ROLES:
        seen.setdefault(model_for(role), []).append(role)
    parts = [f"{m} ${price_for(m)[0]:g}/${price_for(m)[1]:g} ({', '.join(rs)})" if price_for(m) else f"{m} price n/a ({', '.join(rs)})" for m, rs in seen.items()]
    return ("List prices per 1M tokens (input/output): " + "; ".join(parts)
            + ". Check openai.com/api/pricing. Cached input is billed lower, so real API cost is at or below these numbers.")


def tool_cost_table(stages_):
    from .roles import PRICES
    rows = ["| Stage | Model | Calls | Input tokens | Cached | Output tokens | List price (USD) |", "|---|---|---|---|---|---|---|"]
    for s in stages_:
        u = s.get("usage")
        if not u:
            continue
        pin, pout = PRICES.get(s.get("model", ""), (0, 0))
        usd = u["input_tokens"] / 1e6 * pin + u["output_tokens"] / 1e6 * pout
        rows.append(f"| {s['stage']} | {s.get('model', '')} | {u.get('calls', '')} | {u['input_tokens']:,} | {u.get('cache_read_tokens', 0):,} | {u['output_tokens']:,} | {usd:.3f} |")
    return "\n".join(rows) if len(rows) > 2 else "(no tool usage reported)"
