# ML Trading Bot

A paper trading bot that monitors US congressional stock disclosures, scores them by conviction, and uses a Random Forest classifier to filter signals before executing trades on Alpaca.

Built in two phases:
- **trading_bot**: rule-based signal scoring and regime filter
- **ml_trading_bot**: ML classifier replaces the static threshold with a learned win-probability model

---

## DISCLAIMER

**Paper trading only** — This bot trades on Alpaca paper (simulated) accounts. No real money is at risk.

**Not financial advice** — This is an educational/research project. Do not use for actual trading without thorough testing and professional review.

**Limited dataset** — Model trained on 49 historical signals over 2 months (March–May 2026). This small sample size limits the generalizability of predictions, particularly to different market regimes or longer time horizons.

**VIX dominance** — The Random Forest's most important feature is VIX (37%). Model performance may degrade significantly during regime shifts (e.g., from bull to bear markets).

**No guarantees** — Past performance does not guarantee future results. Congressional stock disclosures, while legally required, may not consistently predict future stock moves.

**Terms of service** — Verify compliance with capitoltrades.com's terms before deployment. Scraping may require permission or rate limiting.

---

## How it works

1. **Scrape** — Playwright scrapes capitoltrades.com for recent congressional stock disclosures
2. **Score** — signals are scored by filing delay, trade size, and trade type (max 12 points)
3. **Regime filter** — SPY 50-day MA and VIX block trades in unfavourable macro conditions
4. **ML filter** — a Random Forest classifier outputs P(win) for each signal; only signals with P(win) >= 0.55 are traded
5. **Size** — position size scales with P(win): 5% of capital at P=0.55, up to 10% at P=1.0
6. **Execute** — fractional market orders placed via Alpaca paper trading API
7. **Track** — positions are logged with a 14-day lookforward exit window
8. **Retrain** — model retrains automatically when new closed positions add labelled data

---

## Project Structure

| File | Purpose |
|------|---------|
| `positions.py` | Entry point — runs the full daily pipeline |
| `main.py` | Scrape, score, regime filter, price fetch |
| `scraper.py` | Playwright scraper for capitoltrades.com |
| `signals.py` | Signal scoring and deduplication |
| `regime.py` | SPY/VIX macro regime filter |
| `features.py` | Feature engineering for the ML model |
| `model.py` | Random Forest classifier, train/predict/retrain |
| `validate.py` | Walk-forward validation |
| `broker.py` | Alpaca paper trading integration |
| `backtest.py` | Historical backtest (no filter vs regime filter) |
| `smoke_test.py` | Tests for retrain logic |
| `test_broker.py` | Tests for broker position sizing |

---

## Running the bot

From a Miniconda terminal (not VS Code terminal — .env BOM issue):

```
conda activate ml_trading_bot
cd path\to\ml_trading_bot
python positions.py
```

`positions.py` runs in sequence:
1. `retrain_if_new_data()` — retrain model if training data grew since last run
2. `run_pipeline()` — scrape, score, regime filter, fetch prices
3. `filter_signals()` — ML probability gate (P(win) >= 0.55)
4. `add_signals()` — log new positions, fire Alpaca orders
5. `update_exits()` — close positions whose 14-day window has passed
6. `report()` — print open/closed position summary
7. `account_summary()` — print Alpaca account balance

---

## Scheduling

Windows Task Scheduler task: **CapitolTradesSignal**
- Program: `C:\Users\{enter_username_here}\miniconda3\envs\ml_trading_bot\python.exe`
- Arguments: `positions.py >> data\run_log.txt 2>&1`
- Start in: path to `ml_trading_bot\`
- Runs daily at 10:00 PM BST

---

## Configuration

Create a `.env` file in the project root (UTF-8, no BOM):

```
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
```

Capital settings in `broker.py`:

```python
TOTAL_CAPITAL_USD  = 127.00   # ~£100 (GBP)
MAX_POSITION_PCT   = 0.10     # 10% max per trade
MIN_ORDER_USD      = 5.00     # Alpaca fractional minimum
WIN_PROB_THRESHOLD = 0.55     # ML filter cutoff
```

---

## ML model

- **Algorithm**: Random Forest (200 trees, max_depth=4)
- **Features**: delay_days, size_ordinal, is_buy, is_senate, is_republican, conviction_score, vix, is_bull, filed_on_time, large_trade
- **Top predictors**: VIX (37%), delay_days (22%), is_senate (17%)
- **Cross-val AUC**: 0.731 on 49 training samples
- **Threshold**: P(win) >= 0.55 to trade
- **Retraining**: automatic when `backtest_results.csv` grows (new closed positions)

---

## Dependencies

```
conda
conda activate ml_trading_bot
pip install playwright pandas yfinance alpaca-py python-dotenv scikit-learn joblib scipy
playwright install chromium
```
