#Walk-forward validation
#Tests model honesty by simulating how it would have performed in real time
#Imports
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from features import build_features, make_labels

RESULTS_PATH = Path("data/walkforward_results.csv")


#Walk-forward engine
def walk_forward(df: pd.DataFrame,
                 min_train_months: int = 3,
                 threshold: float = 0.55) -> pd.DataFrame:
    df = df.copy()
    df["traded_date"] = pd.to_datetime(df["traded_date"])
    df = df.sort_values("traded_date").reset_index(drop=True)

    #Builds month labels (year-month period)
    df["ym"] = df["traded_date"].dt.to_period("M")
    months = sorted(df["ym"].unique())

    if len(months) < min_train_months + 1:
        raise ValueError(
            f"Need at least {min_train_months + 1} months of data, "
            f"got {len(months)}."
        )

    all_results = []

    for i in range(min_train_months, len(months)):
        test_month  = months[i]
        train_months = months[:i]

        train_df = df[df["ym"].isin(train_months)].copy()
        test_df  = df[df["ym"] == test_month].copy()

        if train_df.empty or test_df.empty:
            continue

        X_train = build_features(train_df)
        y_train = make_labels(train_df)
        X_test  = build_features(test_df)
        y_test  = make_labels(test_df)

        #Skips windows where training set has only one class
        if len(y_train.unique()) < 2:
            continue

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
        )
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        test_df = test_df.copy()
        test_df["win_prob"]  = proba.round(3)
        test_df["predicted"] = (proba >= threshold).astype(int)
        test_df["actual_win"] = y_test.values
        test_df["train_size"] = len(train_df)
        test_df["test_month"] = str(test_month)

        all_results.append(test_df)

    if not all_results:
        raise ValueError("No test windows produced results. "
                         "Try reducing min_train_months.")

    return pd.concat(all_results, ignore_index=True)


#Evaluates results
def evaluate(results: pd.DataFrame, threshold: float = 0.55):
    #Prints a summary comparing all signals vs ML-filtered signals
    #All signals in test windows
    all_wins  = (results["actual_win"] == 1).sum()
    all_total = len(results)
    all_avg   = results["return_pct"].mean()

    #Only signals the model would have traded
    traded = results[results["win_prob"] >= threshold]
    tr_wins  = (traded["actual_win"] == 1).sum()
    tr_total = len(traded)
    tr_avg   = traded["return_pct"].mean() if tr_total > 0 else 0

    print(f"\n=== Walk-Forward Results ===")
    print(f"Test windows     : {results['test_month'].nunique()} months")
    print(f"Total signals    : {all_total}")
    print()
    print(f"{'':25s}  {'Win rate':>10}  {'Avg return':>10}  {'N signals':>10}")
    print(f"{'All signals':25s}  {all_wins/all_total*100:9.1f}%  {all_avg:9.2f}%  {all_total:10d}")
    if tr_total > 0:
        print(f"{'ML filtered (>={threshold})':25s}  {tr_wins/tr_total*100:9.1f}%  {tr_avg:9.2f}%  {tr_total:10d}")
    else:
        print(f"  No signals passed the {threshold} threshold.")

    #AUC across all test windows
    if len(results["actual_win"].unique()) > 1:
        auc = roc_auc_score(results["actual_win"], results["win_prob"])
        print(f"\nOut-of-sample AUC: {auc:.3f}")
        print("  (0.5 = random, 1.0 = perfect — above 0.55 is useful)")

    #Per-month breakdown
    print(f"\n--- Per-month breakdown ---")
    for month, grp in results.groupby("test_month"):
        traded_grp = grp[grp["win_prob"] >= threshold]
        n_traded = len(traded_grp)
        if n_traded == 0:
            print(f"  {month}: no signals passed threshold")
            continue
        wins = (traded_grp["actual_win"] == 1).sum()
        avg  = traded_grp["return_pct"].mean()
        print(f"  {month}: {wins}/{n_traded} wins, avg {avg:+.2f}%")

#Standalone execution
if __name__ == "__main__":
    source = Path("data/backtest_results.csv")
    if not source.exists():
        print("Run backtest.py first to generate data/backtest_results.csv")
    else:
        print(f"Loading {source} ...")
        df = pd.read_csv(source).dropna(subset=["return_pct"])
        print(f"Resolved signals: {len(df)} across "
              f"{pd.to_datetime(df['traded_date']).dt.to_period('M').nunique()} months\n")

        results = walk_forward(df, min_train_months=1)
        evaluate(results)

        results.to_csv(RESULTS_PATH, index=False)
        print(f"\nDetailed results saved to {RESULTS_PATH}")