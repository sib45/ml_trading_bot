
#Random Forest classifier
#Replaces the static conviction_score >= 7 gate with a learned model
##that outputs P(win) for each signal

import joblib
import json
from datetime import date
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score

from features import build_features, load_training_data

MODEL_PATH = Path("data/model.joblib")
META_PATH  = Path("data/model_meta.json")
MODEL_PATH.parent.mkdir(exist_ok=True)

#Minimum win probability to act on a signal (replaces min_score=7)
WIN_PROB_THRESHOLD = 0.55


#Train
def train(path=None) -> RandomForestClassifier:
    #Trains a Random Forest on historical signals and save to disk
    #Returns the fitted model
    from features import TRADES_CSV
    source = path or Path("data/backtest_results.csv")
    if not source.exists():
        source = TRADES_CSV

    X, y = load_training_data(source)

    print(f"Training on {len(X)} samples | {y.sum()} wins / {(y==0).sum()} losses")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,          # shallow = less overfitting on 49 samples
        min_samples_leaf=3,   # each leaf needs >= 3 samples
        class_weight="balanced",  # compensate for 34:15 imbalance
        random_state=42,
    )

    #Cross-validate before saving (stratified 5-fold)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    print(f"Cross-val AUC  : {scores.mean():.3f} (+/- {scores.std():.3f})")

    #Fit on full dataset
    model.fit(X, y)

    #In-sample report (for reference only — not the real test)
    y_pred = model.predict(X)
    print(f"\nIn-sample report:")
    print(classification_report(y, y_pred, target_names=["loss", "win"]))

    #Feature importances
    importances = pd.Series(model.feature_importances_, index=X.columns)
    print("Feature importances:")
    print(importances.sort_values(ascending=False).to_string())

    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    _save_meta(len(X))
    return model


# Training metadata
def _save_meta(sample_count: int):
    """Persist training metadata so retrain_if_new_data() can detect staleness."""
    META_PATH.parent.mkdir(exist_ok=True)
    meta = {"trained_at": str(date.today()), "sample_count": sample_count}
    META_PATH.write_text(json.dumps(meta, indent=2))


def _load_meta():
    if META_PATH.exists():
        return json.loads(META_PATH.read_text())
    return None


def retrain_if_new_data(path=None) -> bool:
    #Retrain only when the CSV has grown since the last run
    #How it works:
    ##1. Count labelled rows (return_pct not NaN) in the CSV
    ##2. Compare against sample_count in data/model_meta.json
    ##3. If count grew (or no metadata exists), retrain and update meta.
    ##4. Return True if retrain happened, False otherwise positions.py calls this at startup 
    #As positions close and return_pct fills in, the model gets fresher weights automatically
    source = path or Path("data/backtest_results.csv")
    if not source.exists():
        source = Path("data/trades.csv")
    if not source.exists():
        print("No training data found -- skipping retrain.")
        return False

    try:
        from features import load_training_data
        X, y = load_training_data(source)
    except Exception as e:
        print(f"Could not load training data: {e} -- skipping retrain.")
        return False

    current = len(X)
    meta = _load_meta()

    if meta is not None and meta["sample_count"] >= current:
        trained_at = meta["trained_at"]
        print(f"Model up to date ({current} samples, last trained {trained_at}).")
        return False

    if meta is None:
        reason = "no metadata"
    else:
        prev = meta["sample_count"]
        reason = f"data grew {prev} -> {current} samples"
    print(f"Retraining model ({reason})...")
    train(source)
    return True


#Load
def load_model() -> RandomForestClassifier:
    #Loads the saved model from disk (Trains a fresh one if not found)
    if not MODEL_PATH.exists():
        print("No saved model found — training now...")
        return train()
    return joblib.load(MODEL_PATH)


#Predict / filter
def predict_proba(signals: pd.DataFrame) -> pd.Series:
    #Returns P(win) for each row in signals
    #Signals must have the same columns as the training data
    model = load_model()
    X = build_features(signals)
    proba = model.predict_proba(X)[:, 1]   #probability of class 1 (win)
    return pd.Series(proba, index=signals.index, name="win_prob")


def filter_signals(signals: pd.DataFrame,
                   threshold: float = WIN_PROB_THRESHOLD) -> pd.DataFrame:
    #Replaces the static conviction_score gate with a model probability gate
    #Returns only signals where P(win) >= threshold
    probs = predict_proba(signals)
    signals = signals.copy()
    signals["win_prob"] = probs.round(3)
    passed = signals[signals["win_prob"] >= threshold].copy()
    print(f"ML filter: {len(signals)} signals in → {len(passed)} passed "
          f"(threshold={threshold})")
    return passed.sort_values("win_prob", ascending=False).reset_index(drop=True)


#Standalone execution
if __name__ == "__main__":
    print("=== Training Random Forest ===\n")
    model = train()

    print("\n=== Testing filter_signals on training data ===")
    source = Path("data/backtest_results.csv")
    df = pd.read_csv(source).dropna(subset=["return_pct"])
    passed = filter_signals(df)
    print(f"\nPassed signals ({len(passed)}):")
    cols = ["name", "TRADED ISSUER", "trade_type", "win_prob", "return_pct"]
    cols = [c for c in cols if c in passed.columns]
    print(passed[cols].to_string(index=False))

    wins = (passed["return_pct"] > 0).sum()
    total = len(passed)
    avg = passed["return_pct"].mean()
    print(f"\nWin rate on passed signals : {wins}/{total} = {wins/total*100:.1f}%")
    print(f"Avg return on passed signals: {avg:.2f}%")