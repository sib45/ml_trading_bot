The purpose of this trading bot is to:
- Monitor US congressional stock disclosures
- Score them by conviction 
- Filter them against the macro market regime
- Automatically execute paper trades on high-confidence signals (exploiting the informational edge embedded in legally required politician filings).

Starter program: positions.py
positions.py runs the following in sequence:
-   main.run_pipeline
-   add_signals()
-   update_exits()
-   report()
-   account_summary()