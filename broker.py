
#Alpaca paper trading integration
##Converts filtered signals into paper trade orders via the Alpaca API.
import os
from pathlib import Path
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
import pandas as pd

load_dotenv(Path(__file__).parent / ".env")

API_KEY    = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

# paper=True forces the paper trading endpoint regardless of base URL
client = TradingClient(API_KEY, SECRET_KEY, paper=True)

# Capital management
TOTAL_CAPITAL_USD = 127.00   # £100 converted at ~1.27
MAX_POSITION_PCT  = 0.10     # never risk more than 10% on one trade = ~$12.70
MIN_ORDER_USD     = 5.00     # Alpaca fractional minimum


def position_size_usd(conviction_score: int) -> float:
    """
    Scale position size by conviction score (5-12 range).
    Higher conviction = larger allocation, capped at MAX_POSITION_PCT.
    """
    base_pct = 0.05 + (conviction_score - 5) * 0.007   # 5% to ~10%
    pct = min(base_pct, MAX_POSITION_PCT)
    usd = round(TOTAL_CAPITAL_USD * pct, 2)
    return max(usd, MIN_ORDER_USD)


# Order placement
def place_order(ticker: str, trade_type: str, conviction_score: int) -> dict:
    """
    Place a fractional market order on Alpaca paper trading.

    Parameters
    ----------
    ticker         : stock symbol e.g. "MSFT"
    trade_type     : "buy" or "sell"
    conviction_score: integer score from signals engine

    Returns dict with order details or error message.
    """
    if trade_type not in ("buy", "sell"):
        return {"error": f"Unknown trade type: {trade_type}"}

    side   = OrderSide.BUY if trade_type == "buy" else OrderSide.SELL
    notional = position_size_usd(conviction_score)

    try:
        order = client.submit_order(
            MarketOrderRequest(
                symbol=ticker,
                notional=notional,       # fractional dollars
                side=side,
                time_in_force=TimeInForce.DAY,
            )
        )
        result = {
            "order_id":  str(order.id),
            "ticker":    ticker,
            "side":      trade_type,
            "notional":  notional,
            "status":    str(order.status),
        }
        print(f"  ORDER: {trade_type.upper()} ${notional:.2f} of {ticker} | status: {order.status}")
        return result
    except Exception as e:
        print(f"  ORDER FAILED: {ticker} — {e}")
        return {"error": str(e), "ticker": ticker}


#Executes all signals
def execute_signals(signals: pd.DataFrame) -> list[dict]:
    """Place orders for all signals that have a valid ticker."""
    orders = []
    for _, row in signals.iterrows():
        ticker = row.get("ticker")
        if not ticker or pd.isna(ticker):
            continue
        result = place_order(ticker, row["trade_type"], int(row["conviction_score"]))
        orders.append(result)
    return orders


#Account summary
def account_summary():
    acct = client.get_account()
    print("\n=== ALPACA PAPER ACCOUNT ===")
    print(f"Portfolio value : ${float(acct.portfolio_value):,.2f}")
    print(f"Cash            : ${float(acct.cash):,.2f}")
    print(f"Buying power    : ${float(acct.buying_power):,.2f}")
    print("============================\n")


#Standalone run
if __name__ == "__main__":
    from main import run_pipeline

    account_summary()

    enriched = run_pipeline()
    if enriched is not None and not enriched.empty:
        print("\nPlacing orders...")
        orders = execute_signals(enriched)
        success = [o for o in orders if "error" not in o]
        failed  = [o for o in orders if "error" in o]
        print(f"\nOrders placed: {len(success)} success, {len(failed)} failed")

    account_summary()