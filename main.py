#Lesson 6/8 - Daily orchestrator with regime filter
##Runs once per day: scrape -> deduplicate -> regime filter -> score -> enrich -> save + report
import re
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from pathlib import Path

from scraper import scrape_latest_trades
from signals import clean_trades, score_trades, get_signals
from regime import apply_regime_filter


OUTPUT_PATH = Path("data/trades.csv")
OUTPUT_PATH.parent.mkdir(exist_ok=True)


def extract_ticker(issuer):
    match = re.search(r"\n([A-Z]{1,5})(?::[A-Z]{2})?$", str(issuer))
    return match.group(1) if match else None


def fetch_price_on(ticker, date):
    if not ticker or pd.isna(date):
        return None
    try:
        end = date + timedelta(days=7)
        hist = yf.download(ticker, start=date.strftime("%Y-%m-%d"),
                           end=end.strftime("%Y-%m-%d"), progress=False)
        if hist.empty:
            return None
        close = hist["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        return float(close.iloc[0])
    except Exception:
        return None


def add_price_impact(signals, lookforward_days=30):
    df = signals.copy()
    df["ticker"] = df["TRADED ISSUER"].apply(extract_ticker)
    price_at_trade, price_after_n = [], []
    for _, row in df.iterrows():
        ticker = row["ticker"]
        date = row["traded_date"]
        p0 = fetch_price_on(ticker, date)
        p1 = fetch_price_on(ticker, date + timedelta(days=lookforward_days)) if p0 else None
        price_at_trade.append(p0)
        price_after_n.append(p1)
    df["price_at_trade"] = price_at_trade
    df["price_after_n"] = price_after_n
    df["price_change_pct"] = (
        (df["price_after_n"] - df["price_at_trade"]) / df["price_at_trade"] * 100
    ).round(2)
    return df


def merge_with_existing(new_df):
    if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0:
        existing = pd.read_csv(OUTPUT_PATH, parse_dates=["traded_date"])
        combined = pd.concat([existing, new_df], ignore_index=True)
        dedup_keys = [c for c in ["name", "TRADED ISSUER", "trade_type", "traded_date"] if c in combined.columns]
        combined = combined.drop_duplicates(subset=dedup_keys).reset_index(drop=True)
    else:
        combined = new_df
    combined.to_csv(OUTPUT_PATH, index=False)
    return combined


def run_pipeline(min_score=7, lookforward_days=14):
    today = datetime.today().strftime("%Y-%m-%d")
    print(f"\n=== Capitol Trades Signal Run | {today} ===")

    print("Scraping latest trades...")
    raw = scrape_latest_trades()
    cleaned = clean_trades(raw)
    scored = score_trades(cleaned)
    signals = get_signals(scored, min_score=min_score)
    print(f"High-conviction signals (deduplicated): {len(signals)}")

    signals = apply_regime_filter(signals)
    print(f"After regime filter: {len(signals)}")

    if signals.empty:
        print("No signals pass today.")
        return signals

    print("Fetching prices...")
    enriched = add_price_impact(signals, lookforward_days=lookforward_days)
    all_data = merge_with_existing(enriched)
    print(f"Total signals on record: {len(all_data)}")

    display_cols = ["name", "ticker", "trade_type", "traded_date", "trend", "vix",
                    "conviction_score", "price_at_trade", "price_after_n", "price_change_pct"]
    display_cols = [c for c in display_cols if c in enriched.columns]
    print()
    print(enriched[display_cols].to_string(index=False))
    print(f"\nSaved to {OUTPUT_PATH}")
    return enriched


if __name__ == "__main__":
    run_pipeline()