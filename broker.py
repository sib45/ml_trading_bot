
#Alpaca paper trading integration
#Alpaca paper trading integration
##Converts filtered signals into paper trade orders via the Alpaca API
#Positon size is scaled by conviction_score (rule-based, 5-12) or win_prob (ML, 0.55-1.0)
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

#paper=True forces the paper trading endpoint regardless of base URL
client = TradingClient(API_KEY, SECRET_KEY, paper=True)

#Capital management
TOTAL_CAPITAL_USD  = 127.00   #£100 at ~1.27
MAX_POSITION_PCT   = 0.10     #hard cap: 10% per trade = $12.70
MIN_ORDER_USD      = 5.00     #Alpaca fractional minimum
WIN_PROB_THRESHOLD = 0.55     #signals below this are not traded


def position_size_usd(win_prob: float) -> float:
    #Scale notional by model win probability
    #Mapping:
    ##P=0.55  ->  5%  of capital  ($6.35)
    ##P=0.70  ->  7.5%            ($9.53)
    ##P=0.85  ->  10% of capital  ($12.70) <- hard cap

    #Formula: linearly interpolates between MIN_PCT and MAX_POSITION_PCT
    #over the tradeable range [WIN_PROB_THRESHOLD, 1.0]

    #A signal with P=0.90 is worth investing more than at P=0.56
    #Kelly-style sizing without needing the full Kelly fraction calculation
    MIN_PCT = 0.05
    prob = max(WIN_PROB_THRESHOLD, min(float(win_prob), 1.0))
    #Normalises to [0, 1] within the tradeable range
    t = (prob - WIN_PROB_THRESHOLD) / (1.0 - WIN_PROB_THRESHOLD)
    pct = MIN_PCT + t * (MAX_POSITION_PCT - MIN_PCT)
    usd = round(TOTAL_CAPITAL_USD * pct, 2)
    return max(usd, MIN_ORDER_USD)



#Order placement
def place_order(ticker: str, trade_type: str, win_prob: float) -> dict:
    #Places a fractional market order sized by model win probability
    #Parameters:
    ##ticker     : stock symbol e.g. "MSFT"
    ##trade_type : "buy" or "sell"
    ##win_prob   : P(win) from the ML model (0.0 - 1.0)
    
    if trade_type not in ("buy", "sell"):
        return {"error": f"Unknown trade type: {trade_type}"}

    side     = OrderSide.BUY if trade_type == "buy" else OrderSide.SELL
    notional = position_size_usd(win_prob)

    try:
        order = client.submit_order(
            MarketOrderRequest(
                symbol=ticker,
                notional=notional,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
        )
        result = {
            "order_id": str(order.id),
            "ticker":   ticker,
            "side":     trade_type,
            "notional": notional,
            "win_prob": win_prob,
            "status":   str(order.status),
        }
        print(f"  ORDER: {trade_type.upper()} ${notional:.2f} of {ticker} "
              f"| P(win)={win_prob:.2f} | status: {order.status}")
        return result
    except Exception as e:
        print(f"  ORDER FAILED: {ticker} — {e}")
        return {"error": str(e), "ticker": ticker}


#Executes all signals
def execute_signals(signals: pd.DataFrame) -> list[dict]:
    #Places orders for all signals that have a valid ticker and win_prob
    #Falls back to conviction_score-based sizing if win_prob is absent
    ##(keeps compatibility with rule-based positions.py)
    orders = []
    for _, row in signals.iterrows():
        ticker = row.get("ticker")
        if not ticker or pd.isna(ticker):
            continue

        #Uses ML win_prob if available, else convert conviction_score
        if "win_prob" in row and pd.notna(row["win_prob"]):
            prob = float(row["win_prob"])
        else:
            #Fallback: map conviction_score 5-12 -> 0.55-0.90
            score = float(row.get("conviction_score", 7))
            prob  = 0.55 + (score - 5) / (12 - 5) * 0.35

        result = place_order(ticker, row["trade_type"], prob)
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


#Sizing preview (no API call)
def sizing_table():
    """Print how much gets allocated at each probability level."""
    print("\n=== Position sizing by win probability ===")
    print(f"  {'P(win)':>8}  {'Notional':>10}  {'% of capital':>14}")
    for p in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        usd = position_size_usd(p)
        pct = usd / TOTAL_CAPITAL_USD * 100
        print(f"  {p:>8.2f}  ${usd:>9.2f}  {pct:>13.1f}%")
    print()


#Standalone run
if __name__ == "__main__":
    sizing_table()

    from main import run_pipeline
    from model import filter_signals

    account_summary()

    enriched = run_pipeline()
    if enriched is not None and not enriched.empty:
        passed = filter_signals(enriched)
        if not passed.empty:
            print("\nPlacing ML-sized orders...")
            orders = execute_signals(passed)
            success = [o for o in orders if "error" not in o]
            failed  = [o for o in orders if "error" in o]
            print(f"\nOrders placed: {len(success)} success, {len(failed)} failed")
        else:
            print("No signals passed the ML filter today.")

    account_summary()