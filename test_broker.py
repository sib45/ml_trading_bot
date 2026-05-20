import pandas as pd
from broker import position_size_usd, execute_signals, WIN_PROB_THRESHOLD

#Test 1: size at threshold >= min order
usd_min = position_size_usd(WIN_PROB_THRESHOLD)
assert usd_min >= 5.00, f"Min floor failed: {usd_min}"
print(f"Test 1 PASS  size at threshold={WIN_PROB_THRESHOLD}: ${usd_min:.2f}")

#Test 2: size at P=1.0 = max notional
usd_max = position_size_usd(1.0)
assert abs(usd_max - 12.70) < 0.02, f"Max cap failed: {usd_max}"
print(f"Test 2 PASS  size at P=1.00: ${usd_max:.2f}")

#Test 3: monotonic scaling
probs = [0.55, 0.65, 0.75, 0.85, 0.95]
sizes = [position_size_usd(p) for p in probs]
assert sizes == sorted(sizes), f"Not monotonic: {sizes}"
print(f"Test 3 PASS  monotonic: {[round(s,2) for s in sizes]}")

#Test 4: execute_signals uses win_prob column
import broker
def fake_order(ticker, trade_type, win_prob):
    return {"ticker": ticker, "side": trade_type, "win_prob": win_prob,
            "notional": position_size_usd(win_prob)}
broker.place_order = fake_order

df = pd.DataFrame([
    {"ticker": "AAPL", "trade_type": "buy",  "win_prob": 0.72, "conviction_score": 8},
    {"ticker": "MSFT", "trade_type": "sell", "win_prob": 0.60, "conviction_score": 7},
])
orders = execute_signals(df)
assert len(orders) == 2
assert orders[0]["win_prob"] == 0.72
assert orders[1]["win_prob"] == 0.60
print(f"Test 4 PASS  execute_signals with win_prob: {[(o['ticker'],round(o['notional'],2)) for o in orders]}")

#Test 5: fallback when win_prob absent
df2 = pd.DataFrame([
    {"ticker": "GOOG", "trade_type": "buy", "conviction_score": 10},
])
orders2 = execute_signals(df2)
assert len(orders2) == 1
assert orders2[0]["win_prob"] >= WIN_PROB_THRESHOLD
print(f"Test 5 PASS  fallback conv_score->prob: P(win)={orders2[0]['win_prob']:.3f}")

print()
print("Broker tests: 5/5 PASSED")