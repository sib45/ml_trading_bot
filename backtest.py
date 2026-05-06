#Backtest engine with regime filter
import pandas as pd
from datetime import datetime, timedelta

from scraper import scrape_pages
from signals import clean_trades, score_trades, get_signals
from main import extract_ticker, fetch_price_on
from regime import apply_regime_filter


TODAY = datetime.today().date()
LOOKFORWARD_DAYS = 14


def load_historical_signals(n_pages=10, min_score=5, use_regime_filter=False):
    print(f"Scraping {n_pages} pages of historical trades...")
    raw = scrape_pages(n_pages=n_pages)
    print(f"  Total rows scraped: {len(raw)}")

    cleaned = clean_trades(raw)
    scored = score_trades(cleaned)
    signals = get_signals(scored, min_score=min_score)
    print(f"  After score filter (>={min_score}): {len(signals)}")

    if use_regime_filter:
        signals = apply_regime_filter(signals)
        print(f"  After regime filter: {len(signals)}")

    signals["ticker"] = signals["TRADED ISSUER"].apply(extract_ticker)
    signals = signals[signals["ticker"].notna()].copy()
    print(f"  After ticker filter: {len(signals)}")

    cutoff = pd.Timestamp(TODAY - timedelta(days=LOOKFORWARD_DAYS))
    signals = signals[signals["traded_date"] <= cutoff].copy()
    print(f"  After date cutoff ({cutoff.date()}): {len(signals)}")

    return signals


def price_signals(signals):
    entry, exit_ = [], []
    for _, row in signals.iterrows():
        p0 = fetch_price_on(row["ticker"], row["traded_date"])
        p1 = fetch_price_on(row["ticker"], row["traded_date"] + timedelta(days=LOOKFORWARD_DAYS))
        entry.append(p0)
        exit_.append(p1)

    signals = signals.copy()
    signals["entry_price"] = entry
    signals["exit_price"] = exit_
    signals = signals[signals["entry_price"].notna() & signals["exit_price"].notna()].copy()
    print(f"  After price fetch: {len(signals)} signals with complete data")

    signals["return_pct"] = (
        (signals["exit_price"] - signals["entry_price"]) / signals["entry_price"] * 100
    ).round(2)
    signals.loc[signals["trade_type"] == "sell", "return_pct"] *= -1
    return signals


def summarise(signals, label=""):
    if signals.empty:
        print(f"\nNo completed signals{' (' + label + ')' if label else ''}.")
        return
    total = len(signals)
    wins  = (signals["return_pct"] > 0).sum()
    tag   = f" [{label}]" if label else ""
    print(f"\n========== BACKTEST RESULTS{tag} ==========")
    print(f"Lookforward window : {LOOKFORWARD_DAYS} days")
    print(f"Signals evaluated  : {total}")
    print(f"Win rate           : {wins}/{total} ({wins/total*100:.1f}%)")
    print(f"Avg return         : {signals['return_pct'].mean():.2f}%")
    print(f"Median return      : {signals['return_pct'].median():.2f}%")
    print(f"Best trade         : {signals['return_pct'].max():.2f}%")
    print(f"Worst trade        : {signals['return_pct'].min():.2f}%")
    print(f"Cumulative return  : {signals['return_pct'].sum():.2f}%")
    print("=" * (38 + len(tag)) + "\n")


if __name__ == "__main__":
    #Run A: no regime filter (baseline)
    sig_base = load_historical_signals(n_pages=10, min_score=5, use_regime_filter=False)
    priced_base = price_signals(sig_base)
    summarise(priced_base, label="no regime filter")

    #Run B: with regime filter
    print("\n--- Re-running with regime filter ---")
    sig_regime = load_historical_signals(n_pages=10, min_score=5, use_regime_filter=True)
    priced_regime = price_signals(sig_regime)
    summarise(priced_regime, label="with regime filter")

    priced_regime.to_csv("data/backtest_results.csv", index=False)
    print("Saved to data/backtest_results.csv")