# Setup Guide

## Prerequisites
- Python 3.10+ (tested on 3.12 with Miniconda)
- Git
- Alpaca paper trading account (free)

## Installation

### 1. Clone the repository
```bash
git clone <repo-url>
cd ml_trading_bot
```

### 2. Create conda environment (or use your device's environment)
```
conda create -n ml_trading_bot python=3.12
conda activate ml_trading_bot
```

### 3. Install any dependencies
```
pip install -r requirements.txt
playwright install chromium
```

### 4. Configure API keys
ALPACA_API_KEY=enter_api_key_here
ALPACA_SECRET_KEY=enter_secret_key_here

### 5. Verify installation
```
python smoke_test.py #Tests retrain logic
python test_broker.py #Tests position sizing
```

## Running the bot
conda activate ml_trading_bot
python positions.py

## Configuration
Edit broker.py to adjust:
```
TOTAL_CAPITAL_USD  = 127.00     #Total account value
MAX_POSITION_PCT   = 0.10       #Max size per trade 
MIN_ORDER_USD      = 5.00       #Minimum order size
WIN_PROB_THRESHOLD = 0.55       #ML filter cutoff
```

## Troubleshooting

### ".env not found" or API keys are None
Ensure `.env` is UTF-8 encoded without BOM
Run from your virtual environment (e.g. Anaconda) or where your dependencies are installed

### Model not found
The model will auto-train on first run
Check `data/model.joblib` and `data/model_meta.json`

### Alpaca orders failing
Verify ALPACA_API_KEY and ALPACA_SECRET_KEY in .env
Ensure `paper=True` in `broker.py` (not production trading)
Check that account has sufficient buying power
