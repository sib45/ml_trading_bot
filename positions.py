"""
Lesson 9 - Paper trading position log
Tracks open positions from signals, shows what to exit today,
and updates exit prices once the lookforward window has passed.

Lesson 10 bridge: optionally fires Alpaca orders when broker.py is available.
Import failures are caught so positions.py works standalone without broker.py.
"""
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from pathlib import Path
from main import fetch_price_on

#Optional broker bridge - positions.py works fine without it
try:
    from broker import place_order, execute_signals, account_summary
    BROKER_AVAILABLE = True
except Exception:
    BROKER_AVAILABLE = False


POSITIONS_PATH = Path("data/positions.csv")
POSITIONS_PATH.parent.mkdir(exist_ok=True)
LOOKFORWARD_DAYS = 14
TODAY = pd.Timestamp(datetime.today().date())


#Loads/saves
def load_positions() -> pd.DataFrame:
    if POSITIONS_PATH.exists() and POSITIONS_PATH.stat().st_size > 0:
        df = pd.read_csv(POSITIONS_PATH, parse_dates=["entry_date", "exit_due_date"])
        return df
    return pd.DataFrame(columns=[
        "name", "ticker", "trade_type", "entry_date", "entry_price",
        "exit_due_date", "exit_price", "return_pct", "status"
    ])


def save_positions(df: pd.DataFrame):
    df.to_csv(POSITIONS_PATH, index=False)


#Adds new signals as open positions
def add_signals(signals: pd.DataFrame):
    """Convert new regime-filtered signals into open positions."""
    positions = load_positions()

    new_rows = []
    new_signals_for_broker = []

    for _, row in signals.iterrows():
        ticker = row.get("ticker")
        if not ticker or pd.isna(ticker):
            continue

        entry_date = pd.Timestamp(row["traded_date"])
        exit_due   = entry_date + timedelta(days=LOOKFORWARD_DAYS)

        # Skip if already tracked
        existing = positions[
            (positions["ticker"] == ticker) &
            (positions["entry_date"] == entry_date) &
            (positions["trade_type"] == row["trade_type"])
        ]
        if not existing.empty:
            continue

        entry_price = row.get("price_at_trade")
        new_rows.append({
            "name":          row["name"],
            "ticker":        ticker,
            "trade_type":    row["trade_type"],
            "entry_date":    entry_date,
            "entry_price":   entry_price,
            "exit_due_date": exit_due,
            "exit_price":    None,
            "return_pct":    None,
            "status":        "open",
        })
        new_signals_for_broker.append(row)

    if new_rows:
        positions = pd.concat([positions, pd.DataFrame(new_rows)], ignore_index=True)
        save_positions(positions)
        print(f"Added {len(new_rows)} new position(s).")

        #broker bridge: place orders for genuinely new signals only ---
        if BROKER_AVAILABLE and new_signals_for_broker:
            print("Placing Alpaca orders for new signals...")
            new_df = pd.DataFrame(new_signals_for_broker)
            execute_signals(new_df)
        elif not BROKER_AVAILABLE:
            print("  (broker not available - skipping Alpaca orders)")
    else:
        print("No new positions to add.")

    return positions


#Fills exit prices for positions whose window has passed
def update_exits():
    positions = load_positions()
    due = positions[(positions["status"] == "open") & (positions["exit_due_date"] <= TODAY)]

    if due.empty:
        print("No positions due for exit today.")
        return positions

    updated = 0
    for idx, row in due.iterrows():
        exit_price = fetch_price_on(row["ticker"], row["exit_due_date"])
        if exit_price is None:
            continue

        ret = (exit_price - row["entry_price"]) / row["entry_price"] * 100
        if row["trade_type"] == "sell":
            ret *= -1

        positions.at[idx, "exit_price"]  = round(exit_price, 4)
        positions.at[idx, "return_pct"]  = round(ret, 2)
        positions.at[idx, "status"]      = "closed"
        updated += 1

    if updated:
        save_positions(positions)
        print(f"Closed {updated} position(s).")

    return positions


#Report
def report():
    positions = load_positions()
    if positions.empty:
        print("No positions on record.")
        return

    open_pos   = positions[positions["status"] == "open"]
    closed_pos = positions[positions["status"] == "closed"]

    print(f"\n=== POSITION REPORT | {TODAY.date()} ===")
    print(f"Open positions  : {len(open_pos)}")
    print(f"Closed positions: {len(closed_pos)}")

    if not open_pos.empty:
        print("\n--- OPEN ---")
        print(open_pos[["name", "ticker", "trade_type", "entry_date",
                         "entry_price", "exit_due_date"]].to_string(index=False))

    # Positions due for exit today or overdue
    due = open_pos[open_pos["exit_due_date"] <= TODAY]
    if not due.empty:
        print("\n*** EXIT ALERT - these positions are due to be closed ***")
        print(due[["name", "ticker", "trade_type", "entry_date",
                   "entry_price", "exit_due_date"]].to_string(index=False))

    if not closed_pos.empty:
        wins = (closed_pos["return_pct"] > 0).sum()
        total = len(closed_pos)
        print(f"\n--- CLOSED ({wins}/{total} wins, avg {closed_pos['return_pct'].mean():.2f}%) ---")
        print(closed_pos[["name", "ticker", "trade_type", "entry_date",
                           "entry_price", "exit_price", "return_pct"]].to_string(index=False))


#Runs the pipeline
if __name__ == "__main__":
    from main import run_pipeline

    if BROKER_AVAILABLE:
        account_summary()

    # 1. Get today's filtered signals and add any new ones as positions
    #    (broker orders fired automatically inside add_signals for new entries)
    enriched = run_pipeline()
    if enriched is not None and not enriched.empty:
        add_signals(enriched)

    # 2. Close out any positions whose exit window has passed
    update_exits()

    # 3. Print the full position report
    report()

    if BROKER_AVAILABLE:
        account_summary()