"""
Short-term reversal (Jegadeesh, 1990; Lehmann, 1990).
Each week: buy last week's biggest losers, short last week's biggest winners.
Costs matter a lot here: try --cost-bps 0, 10 and 30 and watch the edge vanish.

Guide: strategies/equities/short-term-reversal.md
By @51bodila (awesome-chatgpt-trading, MIT) · maths at https://hft.md
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from qtlib import base_args, load_prices, backtest, report, rank_long_short, maybe_plot

UNIVERSE = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "XOM", "JNJ", "PG", "KO", "PEP", "WMT", "HD", "BAC", "CVX", "PFE", "MRK", "INTC", "CSCO", "ORCL", "DIS", "MCD", "NKE", "T"]

def main():
    p = base_args(__doc__.splitlines()[1], UNIVERSE, start="2012-01-01")
    p.add_argument("--lookback", type=int, default=5)
    a = p.parse_args()
    px = load_prices(a.tickers, a.start, a.end, a.synthetic)
    score = -(px / px.shift(a.lookback) - 1)                      # losers get high scores
    w = rank_long_short(score, 0.2)
    fridays = w.index[w.index.day_of_week == 4]
    w = w.loc[w.index.isin(fridays)].reindex(w.index).ffill().fillna(0.0)
    res = backtest(px, w, a.cost_bps)
    report(res, "weekly reversal", px.pct_change().mean(axis=1))
    maybe_plot(res, "weekly reversal", a.plot)

if __name__ == "__main__":
    main()
