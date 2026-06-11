#Centralised configuration for paths and parameters
from pathlib import Path

#Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = DATA_DIR / "model.joblib"
META_PATH = DATA_DIR / "model_meta.json"
TRADES_CSV = DATA_DIR / "trades.csv"
BACKTEST_CSV = DATA_DIR / "backtest_results.csv"

#Ensure data directory exists
DATA_DIR.mkdir(exist_ok=True)

#Capital management
TOTAL_CAPITAL_USD = 127.00   #£100 at ~1.27
MAX_POSITION_PCT = 0.10      #hard cap: 10% per trade = $12.70
MIN_ORDER_USD = 5.00         #Alpaca fractional minimum
WIN_PROB_THRESHOLD = 0.55    #ML filter cutoff