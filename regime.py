"""
Lesson 8 (revised) - Market regime filter
Uses two complementary signals:
  1. SPY 50-day MA trend  (longer window avoids V-shaped crash false signals)
  2. VIX level            (high fear = opportunity, not a reason to avoid buys)

Logic:
  - buy  signals: pass unless SPY is in a sustained downtrend (below 50d MA)
                  AND VIX < 25 (i.e. not a panic bottom worth buying into)
  - sell signals: pass unless market is in a clear uptrend
                  AND VIX < 20 (complacent market - contrarian sell is weak)
"""
import pandas as pd
import yfinance as yf
from datetime import timedelta
from functools import lru_cache


@lru_cache(maxsize=1)
def _load_market_data():
    """Download 2 years of SPY and VIX daily data (cached for the session)."""
    spy = yf.download("SPY", period="2y", progress=False)["Close"]
    vix = yf.download("^VIX", period="2y", progress=False)["Close"]

    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0]
    if isinstance(vix, pd.DataFrame):
        vix = vix.iloc[:, 0]

    spy = spy.rename("spy_close")
    ma50 = spy.rolling(50).mean().rename("ma50")
    vix = vix.rename("vix")

    return pd.concat([spy, ma50, vix], axis=1)


def market_regime(date: pd.Timestamp) -> dict:
    """
    Return a dict with keys: trend ('bull'/'bear'/'unknown'), vix (float).
    """
    df = _load_market_data()
    date = pd.Timestamp(date).normalize()

    for offset in range(6):
        check = date - timedelta(days=offset)
        if check in df.index:
            row = df.loc[check]
            if pd.isna(row["ma50"]):
                return {"trend": "unknown", "vix": None}
            trend = "bull" if row["spy_close"] > row["ma50"] else "bear"
            return {"trend": trend, "vix": round(float(row["vix"]), 1)}

    return {"trend": "unknown", "vix": None}


def apply_regime_filter(signals: pd.DataFrame) -> pd.DataFrame:
    """
    Block a signal only when market evidence is clearly against it:
      - Block buy  when: sustained bear (SPY < 50d MA) AND VIX < 25
                         (downtrend but no panic = no contrarian bottom)
      - Block sell when: sustained bull (SPY > 50d MA) AND VIX < 20
                         (uptrend and complacent = contrarian sell is weak)
    All other combinations pass.
    """
    df = signals.copy()
    regimes = df["traded_date"].apply(market_regime)
    df["trend"] = regimes.apply(lambda r: r["trend"])
    df["vix"]   = regimes.apply(lambda r: r["vix"])

    def passes(row):
        trend, vix, ttype = row["trend"], row["vix"], row["trade_type"]
        if trend == "unknown" or vix is None:
            return True
        if ttype == "buy"  and trend == "bear" and vix < 25:
            return False   # quiet bear market - avoid buying
        if ttype == "sell" and trend == "bull" and vix < 20:
            return False   # complacent bull market - contrarian sell is weak
        return True

    mask = df.apply(passes, axis=1)
    return df[mask].reset_index(drop=True)


if __name__ == "__main__":
    from scraper import scrape_latest_trades
    from signals import clean_trades, score_trades, get_signals

    raw = scrape_latest_trades()
    cleaned = clean_trades(raw)
    scored = score_trades(cleaned)
    signals = get_signals(scored, min_score=7)

    print(f"Before regime filter: {len(signals)}")
    filtered = apply_regime_filter(signals)
    print(f"After  regime filter: {len(filtered)}")
    print()
    print(filtered[["name", "TRADED ISSUER", "trade_type", "traded_date",
                     "trend", "vix", "conviction_score"]].to_string(index=False))