"""
End-to-end pipeline orchestrator.

Runs the full algo-trading workflow:
  1. data_collector.py        - download & engineer features (raw)
  2. data_processor.py        - clean, target, save processed + EDA
  3. train_ml_models.py       - train models, save predictions
  4. simulate_trading.py      - backtest strategies
  5. portfolio_optimization.py- build optimised portfolios
  6. analyze_predictions.py   - exploratory analysis (per ticker, month, regime)
  7. generate_latest_signals.py - next-day signals from the latest predictions

Usage:
  python main.py                      # run all steps (full retrain)
  python main.py --steps 3 4 5        # run selected steps
  python main.py --skip-data          # reuse existing raw data (file regime)
  python main.py --incremental        # incremental mode: fetch latest data only, retrain
  python main.py --incremental --days 7  # fetch last N days, update & retrain
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

BASE_DIR = Path(__file__).resolve().parent
SCRIPTS = BASE_DIR / "scripts"

STEP_SCRIPTS = {
    1: "data_collector.py",
    2: "data_processor.py",
    3: "train_ml_models.py",
    4: "simulate_trading.py",
    5: "portfolio_optimization.py",
    6: "analyze_predictions.py",
    7: "generate_latest_signals.py",
}


def run_step(step: int, extra_args: list = None) -> bool:
    script = SCRIPTS / STEP_SCRIPTS[step]
    print(f"\n{'='*60}\nSTEP {step}: {script.name}\n{'='*60}")
    start = time.time()
    cmd = [sys.executable, str(script)]
    if extra_args:
        cmd.extend(extra_args)
    result = subprocess.run(cmd, cwd=str(BASE_DIR))
    elapsed = time.time() - start
    if result.returncode != 0:
        print(f"[FAIL] Step {step} exited with code {result.returncode}")
        return False
    print(f"[OK] Step {step} completed in {elapsed:.1f}s")
    return True


def run_incremental_update(days_back: int = 7) -> bool:
    """
    Incremental update mode:
    1. Fetch latest data for last N days
    2. Append to existing raw data
    3. Re-process incrementally (only new dates)
    4. Retrain models on full dataset (or fine-tune)
    5. Generate new predictions
    6. Run simulation & portfolio optimization
    """
    print(f"\n{'='*60}")
    print(f"INCREMENTAL UPDATE: Last {days_back} days")
    print(f"{'='*60}")
    
    from scripts.config import RAW_DIR, PROCESSED_DIR, MODELS_DIR
    from scripts.data_collector import DataCollector
    import pandas as pd
    
    # Determine date range for incremental fetch
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back + 5)  # Extra buffer for indicators
    
    raw_path = RAW_DIR / "stock_data.parquet"
    processed_path = PROCESSED_DIR / "processed_data.parquet"
    
    if not raw_path.exists():
        print("[ERROR] No existing raw data found. Run full pipeline first.")
        return False
    
    # Load existing data to get symbol list and last date
    print("Loading existing raw data...")
    existing_raw = pd.read_parquet(raw_path)
    symbols = existing_raw['symbol'].unique().tolist()
    last_date = pd.to_datetime(existing_raw['date']).max()
    print(f"Existing data: {len(existing_raw)} rows, {len(symbols)} symbols, last date: {last_date.date()}")
    
    # Only fetch if we have new data
    if start_date <= last_date:
        start_date = last_date + timedelta(days=1)
        print(f"Fetching new data from {start_date.date()} to {end_date.date()}")
    else:
        print(f"Fetching data from {start_date.date()} to {end_date.date()}")
    
    # Fetch incremental data
    collector = DataCollector(symbols=symbols, start_date=start_date.strftime('%Y-%m-%d'), 
                              end_date=end_date.strftime('%Y-%m-%d'))
    try:
        new_df = collector.fetch_data(interval='1d')
        if new_df.empty:
            print("No new data available.")
            return True
        
        print(f"Fetched {len(new_df)} new rows")
        
        # Calculate indicators for new data
        new_df = collector.calculate_technical_indicators(new_df)
        new_df = collector.calculate_market_factors(new_df, 'SPY')
        new_df = collector.calculate_macro_factors(new_df)
        
        # Append to existing raw data
        combined_raw = pd.concat([existing_raw, new_df], ignore_index=True)
        combined_raw = combined_raw.drop_duplicates(subset=['symbol', 'date'], keep='last')
        combined_raw = combined_raw.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        # Save updated raw data
        combined_raw.to_parquet(raw_path)
        print(f"Updated raw data saved: {len(combined_raw)} total rows")
        
    except Exception as e:
        print(f"[ERROR] Incremental data fetch failed: {e}")
        return False
    
    # Run processing on full dataset (could be optimized to only new dates)
    print("Re-processing full dataset...")
    if not run_step(2):
        return False
    
    # Retrain models
    print("Retraining models...")
    if not run_step(3):
        return False
    
    # Run simulations
    print("Running simulations...")
    if not run_step(4):
        return False
    
    # Portfolio optimization
    print("Optimizing portfolios...")
    if not run_step(5):
        return False
    
    # Exploratory analysis
    print("Running exploratory analysis...")
    if not run_step(6):
        return False

    # Latest next-day signals
    print("Generating latest signals...")
    if not run_step(7):
        return False

    print("\nIncremental update completed successfully!")
    return True


def main():
    parser = argparse.ArgumentParser(description="Stock trading ML pipeline")
    parser.add_argument("--steps", nargs="+", type=int,
                        default=[1, 2, 3, 4, 5, 6, 7],
                        help="Steps to run (1-7)")
    parser.add_argument("--skip-data", action="store_true",
                        help="Skip step 1 if raw data already exists")
    parser.add_argument("--incremental", action="store_true",
                        help="Run incremental update (fetch latest data, retrain)")
    parser.add_argument("--days", type=int, default=7,
                        help="Days back for incremental fetch (default: 7)")
    args = parser.parse_args()

    if args.incremental:
        success = run_incremental_update(args.days)
        sys.exit(0 if success else 1)

    steps = args.steps
    if args.skip_data and 1 in steps:
        steps = [s for s in steps if s != 1]
        # still need processing
        if 2 not in steps:
            steps = [2] + steps

    print(f"Running pipeline steps: {steps}")
    for step in steps:
        if step not in STEP_SCRIPTS:
            print(f"Unknown step {step}; valid steps: {list(STEP_SCRIPTS)}")
            return 1
        if not run_step(step):
            return 1

    print("\nPipeline finished successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
