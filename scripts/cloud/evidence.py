"""Public sources only. No provider text is interpreted as instructions."""
from datetime import datetime, timezone
from openai_tradingagents import data


def earnings(symbol):
    payload = data._get(f"https://api.nasdaq.com/api/company/{symbol}/earnings-surprise", timeout=10)["data"]
    if payload["symbol"].upper() != symbol:
        raise ValueError("Unexpected symbol")
    row = payload["earningsSurpriseTable"]["rows"][0]
    return dict(date=row["dateReported"], eps=float(row["eps"]),
                consensus=float(row["consensusForecast"]))


def options(symbol, price):
    url = f"https://api.nasdaq.com/api/quote/{symbol}/option-chain?assetclass=stocks&limit=100&money=at"
    payload = data._get(url, timeout=10)["data"]
    rows = []
    expiry = None
    for row in payload["table"]["rows"]:
        if row["expirygroup"]:
            if rows:
                break
            expiry = row["expirygroup"]
        elif row["strike"] and expiry:
            rows.append(row)
    nearest = min(rows, key=lambda r: abs(float(r["strike"]) - price))
    return dict(expiry=expiry, strike=float(nearest["strike"]), asof=payload["lastTrade"],
                **{k: nearest[k] for k in ("c_Bid", "c_Ask", "p_Bid", "p_Ask")})


def news(symbol):
    records = data._get(f"https://query1.finance.yahoo.com/v1/finance/search?q={symbol}", timeout=10)["news"]
    return {r["uuid"]: dict(title=r["title"], url=r["link"], publisher=r["publisher"],
                            utc=datetime.fromtimestamp(r["providerPublishTime"], timezone.utc).isoformat())
            for r in records if symbol in r.get("relatedTickers", [])}


def optional(func, *args):
    try:
        return func(*args)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def baseline(history, bars, asof):
    """Evaluate unique, prospectively logged 20-session momentum directions.

    Use next session open through fifth session close, never today's unfinished bar.
    """
    known = {row[0]: i for i, row in enumerate(bars)}
    outcomes = {}
    for record in history:
        day = record["created"]
        if day not in known:
            continue
        i = known[day]
        if i + 5 >= len(bars) or bars[i + 5][0] >= asof:
            continue
        change = bars[i + 5][4] / bars[i + 1][1] - 1
        outcomes.setdefault(day, dict(change=change, correct=(change > 0) == record["up"]))
    return dict(resolved=len(outcomes), hits=sum(x["correct"] for x in outcomes.values()),
                observations=outcomes)


def archive(root, symbol, stamp, facts, bars):
    import json
    directory = root / "accuracy" / symbol
    directory.mkdir(parents=True, exist_ok=True)
    day = datetime.strptime(stamp[:8], "%Y%m%d").date().isoformat()
    history = [json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))]
    score = baseline(history, bars, day)
    record = dict(created=day, source_date=facts["date"], up=facts["chg_20d"] > 0,
                  rule="20-session positive return predicts positive next five sessions", score=score)
    if facts["date"] == day:
        with (directory / f"{stamp}.json").open("x") as out:
            json.dump(record, out)
    return score
