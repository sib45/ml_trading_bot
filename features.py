#Feature engineering
#Converts raw signal data into numerical features for an ML classifier.

import pandas as pd
import numpy as np
from pathlib import Path

#Label definition
# A trade is a win if price_change_pct > 0 for buys, or < 0 for sells
#(i.e. did following the politician make money?)

def make_labels(df: pd.DataFrame) -> pd.Series:
    #Return a binary Series: 1 = trade was profitable, 0 = was not
    ##Rows with missing price_change_pct are dropped upstream
    win = pd.Series(0, index=df.index)
    buy_mask  = df["trade_type"] == "buy"
    sell_mask = df["trade_type"] == "sell"
    win[buy_mask]  = (df.loc[buy_mask,  "return_pct"] > 0).astype(int)
    win[sell_mask] = (df.loc[sell_mask, "return_pct"] < 0).astype(int)
    return win


#Feature definitions
#Maps categorical values to numbers once, consistently
PARTY_MAP   = {"democrat": 0, "republican": 1, "independent": 2}
CHAMBER_MAP = {"house": 0, "senate": 1}
TYPE_MAP    = {"buy": 1, "sell": 0, "exchange": -1}

SIZE_ORDER = {
    "$15k": 0, "$50k": 1, "$100k": 2,
    "$250k": 3, "$500k": 4, "$1m+": 5,
}

def _parse_size(size_raw: str) -> int:
    #Convert size tier string to ordinal 0-5
    if pd.isna(size_raw):
        return 1
    s = str(size_raw).lower()
    for key, val in SIZE_ORDER.items():
        if key in s:
            return val
    return 1


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # Turns an enriched signals DataFrame into a numeric feature matrix

    # Features:
    # delay_days      : how many days after the trade it was filed
    # size_ordinal    : trade size tier (0=smallest, 5=largest)
    # is_buy          : 1 if buy, 0 if sell/exchange
    # is_senate       : 1 if senator, 0 if house member
    # is_republican   : 1 if Republican, 0 otherwise
    # conviction_score: existing composite score (kept as one signal)
    # vix             : VIX at time of trade (market fear)
    # is_bull         : 1 if SPY was in bull trend (above 50-day MA)
    # filed_on_time   : 1 if filed within 30 days (legally timely = suspicious speed)
    # large_trade     : 1 if size >= $250K

    # Returns a DataFrame with one row per signal (all numeric)
    feat = pd.DataFrame(index=df.index)

    # Filing delay
    feat["delay_days"] = pd.to_numeric(df["filed_after_days"], errors="coerce").fillna(45)

    # Trade size (ordinal)
    feat["size_ordinal"] = df["size_raw"].apply(_parse_size)

    # Trade direction
    feat["is_buy"] = (df["trade_type"].str.lower() == "buy").astype(int)

    # Politician chamber
    feat["is_senate"] = df["chamber"].str.lower().map(CHAMBER_MAP).fillna(0).astype(int)

    # Party
    feat["is_republican"] = (df["party"].str.lower() == "republican").astype(int)

    # Existing conviction score
    feat["conviction_score"] = pd.to_numeric(df["conviction_score"], errors="coerce").fillna(5)

    # Macro context
    feat["vix"] = pd.to_numeric(df.get("vix", pd.Series(20, index=df.index)),
                                errors="coerce").fillna(20)
    feat["is_bull"] = (df.get("trend", pd.Series("bull", index=df.index))
                       .str.lower() == "bull").astype(int)

    # Derived binary flags
    feat["filed_on_time"] = (feat["delay_days"] <= 30).astype(int)
    feat["large_trade"]   = (feat["size_ordinal"] >= 3).astype(int)   # >= $250K

    return feat


#Builds x, y from the historical trades CSV
TRADES_CSV = Path("data/trades.csv")

def load_training_data(path: Path = TRADES_CSV) -> tuple[pd.DataFrame, pd.Series]:
    #Load enriched signals from CSV and return (X, y) ready for sklearn.
    #Drops rows where price_change_pct is missing (signal not yet resolved).
    df = pd.read_csv(path)

    #Only keeps resolved trades (exit price known)
    df = df.dropna(subset=["return_pct"]).reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No resolved trades found in {path}. "
                         "Run backtest.py first to populate the CSV.")

    X = build_features(df)
    y = make_labels(df)

    return X, y


#Standalone diagnostics
if __name__ == "__main__":
    #Tries backtest results first (more data), fall back to trades.csv
    candidates = [
        Path("data/backtest_results.csv"),
        Path("data/trades.csv"),
    ]
    source = next((p for p in candidates if p.exists()), None)
    if source is None:
        print("No data found. Run backtest.py first.")
    else:
        print(f"Loading from: {source}")
        df_raw = pd.read_csv(source)
        df_resolved = df_raw.dropna(subset=["return_pct"])
        print(f"Total rows     : {len(df_raw)}")
        print(f"Resolved rows  : {len(df_resolved)}")

        X, y = load_training_data(source)
        print(f"\nFeature matrix : {X.shape[0]} rows x {X.shape[1]} features")
        print(f"Feature names  : {list(X.columns)}")
        print(f"\nClass balance  : {y.value_counts().to_dict()}  (1=win, 0=loss)")
        win_rate = y.mean() * 100
        print(f"Win rate       : {win_rate:.1f}%")
        print(f"\nSample features (first 3 rows):")
        print(X.head(3).to_string())