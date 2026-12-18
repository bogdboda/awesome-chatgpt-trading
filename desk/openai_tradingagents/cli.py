"""openai-tradingagents command line.

  openai-tradingagents AAPL                     run every stage, write one report
  openai-tradingagents AAPL --only brain,vibe   run some stages (brain, vibe, committee, aihf); the judge always runs
  openai-tradingagents AAPL --backend codex     model calls through the Codex CLI (ChatGPT login) instead of the API
  openai-tradingagents AAPL --paper             print the Alpaca PAPER order from the latest AAPL verdict
  openai-tradingagents AAPL --paper --send      send it to Alpaca PAPER (paper-api only)
  openai-tradingagents AAPL --live [--send]     REAL money: off unless OTA_ENABLE_LIVE=yes, live keys and a typed confirmation
  openai-tradingagents audit strategy.py --report backtest.txt
  openai-tradingagents doctor                   what is installed, which keys are set, live gate status
  openai-tradingagents models                   which model does which job, effort and list price
  openai-tradingagents --dry-run AAPL           show every command, call nothing
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .llm import OpenAIClient
from .roles import JOBS, ROLES, effort_for, model_for, price_for

DESCRIPTION = "Proven open-source trading repos, OpenAI models with GPT-6.3 Astra as the brain, one verdict."
BACKENDS = ("auto", "api", "codex")


def load_env(path=".env"):
    for p in (Path(path), Path(__file__).resolve().parent.parent / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if v.strip():
                        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return


def client(dry_run, backend):
    """OpenAIClient with the chosen backend (auto, api or codex). The donor tools read the same choice from OTA_BACKEND."""
    if backend in ("api", "codex"):
        os.environ["OTA_BACKEND"] = backend
    return OpenAIClient(dry_run=dry_run, backend=backend)


def _ver(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=60)
        raw = p.stdout or p.stderr
        txt = raw.decode("utf-8", errors="replace").strip()
        return txt.splitlines()[0][:90] if txt else f"exit {p.returncode}"
    except (FileNotFoundError, subprocess.TimeoutExpired, IndexError) as e:
        return f"missing ({type(e).__name__})"


def _astra_hint(ver_text):
    """Hint when the Codex CLI is too old to run gpt-6.3-astra on a ChatGPT login (needs 0.177.1 or newer)."""
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", ver_text or "")
    if m and tuple(int(x) for x in m.groups()) < (0, 177, 1):
        return "\n                  update for gpt-6.3-astra: npm install -g @openai/codex@latest"
    return ""


def _codex_login():
    """'logged in with ChatGPT' / 'not logged in'. Only a summary is printed, never the account details."""
    try:
        p = subprocess.run([shutil.which("codex") or "codex", "login", "status"], capture_output=True, text=True, timeout=15)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        return f"unknown ({type(e).__name__})"
    txt = (p.stdout + p.stderr).lower()
    if p.returncode == 0 and "logged in" in txt and "not logged in" not in txt:
        return "logged in" + (" with ChatGPT" if "chatgpt" in txt else " with an API key" if "api key" in txt else "")
    return "not logged in (run: codex login)"


def doctor():
    print("Model backend:")
    key = bool(os.environ.get("OPENAI_API_KEY"))
    codex = shutil.which("codex")
    print(f"  OPENAI_API_KEY  {'set' if key else '-'}  (api backend)")
    if codex:
        ver = _ver([codex, '--version'])
        print(f"  codex           {ver}  [{codex}]  {_codex_login()}{_astra_hint(ver)}")
    else:
        print("  codex           missing (codex backend: npm install -g @openai/codex, then codex login)")
    auto = "api" if key else "codex" if codex else "none: set OPENAI_API_KEY or install the Codex CLI"
    print(f"  backend auto -> {auto}")
    print("Tools (separate programs, never imported):")
    from .stages import aihf_exe, vibe_exe
    for label, exe, flag in (("vibe-trading", vibe_exe(), "--version"), ("aihf (optional)", aihf_exe(), "--help")):
        print(f"  {label:15s} {_ver([exe, flag])}  [{exe}]")
    from .stages import vibe_home, vibe_login_ok
    print(f"  vibe login      {'ChatGPT login found' if vibe_login_ok() else '- (codex backend: openai-tradingagents vibe-login)'}  [{vibe_home()}]")
    from .stages import ta_exe
    ta = ta_exe()
    if ta:
        print(f"  tradingagents   {_ver([ta, '--version'])}  [{ta}]")
    else:
        print("  tradingagents   missing (no Windows build; the strategist then answers the same question directly)")
    try:
        import agents  # openai-agents
        print(f"  openai-agents   {getattr(agents, '__version__', 'installed')}")
    except ImportError:
        print("  openai-agents   missing (judge falls back to a plain Responses API call)")
    print("Keys (set or not, values never printed):")
    for k in ["OPENAI_API_KEY", "FINANCIAL_DATASETS_API_KEY", "SEC_USER_AGENT",
              "ALPACA_KEY", "ALPACA_SECRET", "ALPACA_LIVE_KEY", "ALPACA_LIVE_SECRET"]:
        print(f"  {k:28s} {'set' if os.environ.get(k) else '-'}")
    from .rules import env
    kill = Path(env("KILL_SWITCH", "KILL"))
    enabled = os.environ.get("OTA_ENABLE_LIVE", "").strip().lower() == "yes"
    live_keys = bool(os.environ.get("ALPACA_LIVE_KEY") and os.environ.get("ALPACA_LIVE_SECRET"))
    print("Live trading gate (off by default):")
    print(f"  OTA_ENABLE_LIVE=yes          {'yes' if enabled else 'no'}")
    print(f"  live keys                    {'set' if live_keys else '-'}")
    print(f"  kill file {str(kill):18s} {'PRESENT: new orders blocked (paper and live)' if kill.exists() else 'absent'}")
    print(f"  max notional per order       {os.environ.get('OTA_LIVE_MAX_NOTIONAL', '1000')} USD")
    print(f"  status                       {'OPEN (still needs --live --send and a typed confirmation)' if enabled and live_keys and not kill.exists() else 'CLOSED'}")
    return 0


def vibe_login():
    """Vibe-Trading's ChatGPT login, saved in Vibe's own home (the same one the desk runs Vibe in)."""
    from .certs import env as ca_env
    from .stages import vibe_exe, vibe_home, vibe_login_ok
    print(f"Vibe-Trading ChatGPT login (saved in {vibe_home()}, the same place Vibe-Trading itself uses).")
    print("A browser page opens: sign in and approve. If none opens, paste the link it prints into your browser.")
    try:
        code = subprocess.call([vibe_exe(), "provider", "login", "openai-codex"],
                               env={**os.environ, **ca_env(), "VIBE_TRADING_HOME": str(vibe_home())})
    except FileNotFoundError:
        print("vibe-trading is not installed: run install.ps1 / install.sh first")
        return 1
    ok = code == 0 and vibe_login_ok()
    print("Logged in." if ok else f"Login did not finish (exit {code}).")
    return 0 if ok else (code or 1)


def models():
    print(f"{'role':11s} {'model':20s} {'effort':7s} list price per 1M (in/out)  job")
    for role in ROLES:
        m = model_for(role)
        p = price_for(m)  # None for a model missing from roles.PRICES
        price = f"${p[0]:g}/${p[1]:g}" if p else "n/a"
        print(f"{role:11s} {m:20s} {effort_for(role):7s} {price:27s} {JOBS.get(role, '')}")
    print("Prices: check openai.com/api/pricing. On the codex backend calls run on your ChatGPT plan.")
    return 0


def main(argv=None):
    load_env()
    from .certs import env as ca_env
    for k, v in ca_env().items():  # same CA fix for openai-agents / httpx in this process
        os.environ.setdefault(k, v)
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="openai-tradingagents", description=DESCRIPTION)
    ap.add_argument("--dry-run", action="store_true", help="show every command, call nothing (no key needed)")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--backend", choices=BACKENDS, default=os.environ.get("OTA_BACKEND", "auto"),
                    help="auto (API key if set, else Codex CLI), api (OPENAI_API_KEY) or codex (ChatGPT login)")
    cmds = {"audit", "doctor", "models", "score", "vibe-login"}
    takes_value = {"--out", "--only", "--capital", "--report", "--backend"}
    first = next((a for i, a in enumerate(argv) if not a.startswith("-") and (i == 0 or argv[i - 1] not in takes_value)), None)
    if first and first not in cmds:
        ap.add_argument("symbol")
        ap.add_argument("--only", help="comma list of stages: brain, vibe, committee, aihf (ta = brain)")
        ap.add_argument("--capital", type=float, default=10_000)
        ap.add_argument("--deep", action="store_true", help="heavier Vibe-Trading run (2 years, 30 steps): slower and costlier")
        ap.add_argument("--fast", action="store_true", help="cheapest: Vibe-Trading 4 steps + one analyst committee call")
        mode = ap.add_mutually_exclusive_group()
        mode.add_argument("--paper", action="store_true", help="build the Alpaca PAPER order from the latest verdict")
        mode.add_argument("--live", action="store_true", help="REAL money order from the latest verdict (needs OTA_ENABLE_LIVE=yes, live keys, typed confirmation)")
        ap.add_argument("--send", action="store_true", help="with --paper or --live: send the order (without it, only print)")
        args = ap.parse_args(argv)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if args.paper:
            from .paper import paper
            return paper(args.symbol, out, send=args.send)
        if args.live:
            from .live import live
            return live(args.symbol, out, send=args.send)
        from .desk import report_md, run
        llm = client(args.dry_run, args.backend)
        r = run(llm, args.symbol, out, args.capital, args.dry_run, args.only.split(",") if args.only else None, deep=args.deep, fast=args.fast)
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        path = out / f"{r['symbol']}-{stamp}{'-dryrun' if args.dry_run else ''}.md"
        path.write_text(report_md(r, llm.usage.table()), encoding="utf-8")
        (out / f"{r['symbol']}-latest.order.json").write_text(json.dumps(
            {"order": r["order"], "final": r["final"], "generated": r["generated"], "generated_epoch": __import__("time").time(), "dry_run": args.dry_run,
             "capital": args.capital, "max_position_pct": __import__("openai_tradingagents.rules", fromlist=["mandate"]).mandate()["max_position_pct"]},
            indent=1))
        print(f"Backend        {getattr(llm, 'backend', args.backend)}")
        for s in r["stages"]:
            print(f"{s['stage']:14s} {s.get('model', ''):18s} {s['status']}" + (f"  $ {s['command']}" if args.dry_run else ""))
            if str(s["status"]).startswith(("failed", "needs")) and s.get("stderr"):
                print("               " + s["stderr"].splitlines()[0][:200])
        print(f"Judge          {r['judge_engine']}")  # the engine label names the model that really ran
        print(f"Verdict: {r['final']}")
        o = r["order"]
        if o:
            print(f"{o['side'].upper()} {o['qty']} {o['symbol']} · entry {o['entry']} · stop {o['stop']} · Target 1 {o['target_1']} · Target 2 {o['target_2']}")
        print(f"Report: {path}")
        if not args.dry_run:
            from .laws import journal
            journal(out / "journal.csv", r)
        from .pine import write as write_pine
        pine_path = write_pine(r, out, stamp + ("-dryrun" if args.dry_run else ""))
        print(f"TradingView: open Pine Editor, paste {pine_path}, click Add to chart")
        return 0
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="second opinion on a strategy's code and backtest report (strategist finds, judge confirms)")
    a.add_argument("code", nargs="+")
    a.add_argument("--report")
    a.add_argument("--backend", choices=BACKENDS, default=argparse.SUPPRESS, help="same as the top-level --backend")
    sub.add_parser("doctor")
    sub.add_parser("models")
    sub.add_parser("score", help="hit rate, Brier score and calibration of past GO calls in reports/journal.csv")
    sub.add_parser("vibe-login", help="Vibe-Trading's ChatGPT login for the codex backend (once, opens a browser)")
    args = ap.parse_args(argv)
    if args.cmd == "vibe-login":
        return vibe_login()
    if args.cmd == "score":
        from . import data, score
        print(score.report(Path(args.out) / "journal.csv", data.daily_bars))
        return 0
    if args.cmd == "doctor":
        return doctor()
    if args.cmd == "models":
        return models()
    from .audit import audit, audit_md
    llm = client(args.dry_run, args.backend)
    findings, v = audit(llm, args.code, args.report)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"audit-{datetime.now().strftime('%Y%m%d-%H%M')}{'-dryrun' if args.dry_run else ''}.md"
    path.write_text(audit_md(findings, v, llm.usage.table()), encoding="utf-8")
    print(f"Verdict: {v.get('verdict', 'n/a')}\nReport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
