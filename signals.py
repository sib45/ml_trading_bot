#Imports
import pandas as pd

#Step 1: Clean raw scraper output
def clean_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the raw DataFrame returned by scrape_latest_trades()."""
    df = df.copy()

    # Drop unnamed / empty columns
    df = df.loc[:, df.columns.str.strip() != ""]

    # Split "John Smith\nDemocratSenateCA" -> separate fields
    split = df["POLITICIAN"].str.extract(
        r"^(?P<name>.+?)\n(?P<party>Democrat|Republican|Independent)(?P<chamber>Senate|House)(?P<state>[A-Z]{2})$"
    )
    df[["name", "party", "chamber", "state"]] = split

    # Parse PUBLISHED: "16:15\nToday" or "12:30\n02 Jan 2025" -> keep as-is for now
    df["published_raw"] = df["PUBLISHED"]

    # Parse TRADED date: "19 May\n2025" -> "2025-05-19"
    df["traded_date"] = pd.to_datetime(
        df["TRADED"].str.replace("\n", " "), format="%d %b %Y", errors="coerce"
    )

    # FILED AFTER: extract numeric days
    df["filed_after_days"] = (
        df["FILED AFTER"].str.extract(r"(\d+)")[0].astype(float)
    )

    # TYPE: normalise to lowercase
    df["trade_type"] = df["TYPE"].str.lower().str.extract(r"(buy|sell|exchange)")[0]

    # SIZE: extract tier label (text after the icon block)
    df["size_raw"] = df["SIZE"].str.strip()

    # PRICE: strip to plain text
    df["price_raw"] = df["PRICE"].str.strip()

    return df


# Step 2: Score each trade for conviction
##Filing delay score: shorter delay = more suspicious = higher signal
DELAY_SCORE = {
    (0, 10): 5,
    (10, 30): 4,
    (30, 60): 3,
    (60, 180): 2,
    (180, float("inf")): 1,
}

# Size tier keywords -> score
SIZE_SCORE_MAP = {
    "$1M+": 5,
    "$500K": 4,
    "$250K": 3,
    "$100K": 2,
    "$50K": 1,
    "$15K": 0,
}

# Buy signals are more actionable than sells
TYPE_SCORE = {"buy": 2, "sell": 1, "exchange": 0}


def _delay_score(days: float) -> int:
    for (lo, hi), score in DELAY_SCORE.items():
        if lo <= days < hi:
            return score
    return 1


def _size_score(size_raw: str) -> int:
    for keyword, score in SIZE_SCORE_MAP.items():
        if keyword.lower() in size_raw.lower():
            return score
    return 1


def score_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Add a conviction_score column (0-12) to a cleaned DataFrame."""
    df = df.copy()

    df["delay_score"] = df["filed_after_days"].apply(
        lambda d: _delay_score(d) if pd.notna(d) else 1
    )
    df["size_score"] = df["size_raw"].apply(_size_score)
    df["type_score"] = df["trade_type"].map(TYPE_SCORE).fillna(0).astype(int)

    df["conviction_score"] = df["delay_score"] + df["size_score"] + df["type_score"]
    return df


# Step 3: Filter to high-conviction signals
def get_signals(df: pd.DataFrame, min_score: int = 7) -> pd.DataFrame:
    """
    Return only trades that cross the conviction threshold.

    Parameters
    ----------
    df : cleaned + scored DataFrame
    min_score : minimum conviction_score to include (default 7 out of 12)
    """
    signals = df[df["conviction_score"] >= min_score].copy()
    signals = signals.sort_values("conviction_score", ascending=False)

    output_cols = [
        "name", "party", "chamber", "state",
        "TRADED ISSUER", "traded_date", "trade_type",
        "size_raw", "price_raw", "filed_after_days",
        "conviction_score",
    ]
    # Only include columns that exist
    output_cols = [c for c in output_cols if c in signals.columns]
    signals = signals[output_cols].reset_index(drop=True)

    # Deduplicate: same politician + ticker + trade type + traded date = same filing
    dedup_keys = [c for c in ["name", "TRADED ISSUER", "trade_type", "traded_date"] if c in signals.columns]
    signals = signals.drop_duplicates(subset=dedup_keys).reset_index(drop=True)

    return signals


# Quick self-test (run with `python signals.py` to see sample output)
if __name__ == "__main__":
    from scraper import scrape_latest_trades

    raw = scrape_latest_trades()
    cleaned = clean_trades(raw)
    scored = score_trades(cleaned)
    signals = get_signals(scored)

    print(f"\nTotal trades scraped : {len(raw)}")
    print(f"High-conviction signals: {len(signals)}\n")
    print(signals.to_string(index=False))
