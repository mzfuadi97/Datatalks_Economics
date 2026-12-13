# Stock Trading ML Pipeline

An end-to-end machine learning system for algorithmic trading: from data collection and feature engineering through model training, backtesting, and portfolio optimization.

---

## Problem Statement

**Can we systematically predict short-term stock price direction and translate those predictions into profitable trading strategies that outperform a buy-and-hold benchmark?**

- **Universe**: 96 US large-cap equities + sector/factor ETFs (configurable to the full S&P 500)
- **Horizon**: 5-day forward returns
- **Task**: 3-class classification (Down / Hold / Up) at a ±2% threshold
- **Benchmark**: S&P 500 (SPY)
- **Frequency**: Daily bars, 2015-01-02 → 2026-12-11
- **Dataset used here**: 287,320 symbol-days × 317 engineered columns (310 model features including the encoded symbol)

### Why This Is Hard
- Low signal-to-noise in daily returns
- Non-stationary distributions (regime changes)
- Class imbalance (Hold ≈ 52%, Up ≈ 27%, Down ≈ 21%)
- Look-ahead bias traps in backtesting
- Transaction costs erode theoretical edge

---

## Objectives

1. **Reproducible Pipeline**: Single command runs the full workflow (download → process → train → simulate → optimize → analyze)
2. **No Look-Ahead Bias**: Temporal splits, per-symbol causal features, shifted signals, train-only fitting for scaling and portfolio weights
3. **Multiple Model Families**: Tree models (DT, RF, XGBoost) + deep learning (LSTM, GRU); LightGBM supported when available
4. **Realistic Simulation**: Commission, position limits, stop-loss, regime filters, next-day execution
5. **Actionable Output**: Signals with probabilities, portfolio weights, risk metrics
6. **Incremental Updates**: Daily cron job fetches new data, retrains, emits fresh signals

---

## Pipeline Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Data Collection│────▶│  Data Processing│────▶│  Model Training │
│  (YFinance +    │     │  (Clean, Target,│     │  (DT, RF, XGB,  │
│   optional FRED)│     │   Features, EDA)│     │   LSTM, GRU)    │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                                                ┌────────▼────────┐
                                                │  Predictions    │
                                                │  (prob_up,      │
                                                │   prob_down)    │
                                                └────────┬────────┘
                                                         │
                    ┌─────────────────┐     ┌────────────▼────────┐
                    │  Portfolio Opt  │◀────│  Trading Sim      │
                    │  (Equal, InvVol,│     │  (5 strategies,   │
                    │   MaxSharpe,    │     │   iterative,      │
                    │   MinVol)       │     │   regime-filter)  │
                    └─────────────────┘     └───────────────────┘
```

### 7 Stages

| Step | Script | Notebook | Output |
|------|--------|----------|--------|
| 1 | `data_collector.py` | `notebooks/01_data_collection.ipynb` | `data/raw/stock_data.parquet` |
| 2 | `data_processor.py` | `notebooks/02_data_processing.ipynb` | `data/processed/processed_data.parquet` + EDA plots |
| 3 | `train_ml_models.py` | `notebooks/03_model_training.ipynb` | `models/*.pkl`, `data/processed/predictions.parquet` |
| 4 | `simulate_trading.py` | `notebooks/04_trading_simulation.ipynb` | `data/processed/simulation_*.csv` |
| 5 | `portfolio_optimization.py` | `notebooks/05_portfolio_optimization.ipynb` | `data/processed/portfolio_optimization.json` |
| 6 | `analyze_predictions.py` | `notebooks/06_exploratory_analysis.ipynb` | `data/processed/exploratory/` |
| 7 | `generate_latest_signals.py` | `pipeline.ipynb` (Step 7) | `results/latest_signals.csv/.md` |

---

## Quick Start

### Prerequisites
- Python 3.10+
- (Optional) FRED API key for macro data: `export FRED_API_KEY=your_key`

FRED is optional: without it the pipeline falls back to `^VIX` from Yahoo Finance for
volatility-regime features (`MACRO_VIX`, `MACRO_VIX_CHANGE`).

### Local Installation
```bash
git clone <repo>
cd stock-trading-sm-project

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Run full pipeline (default: 96 symbols, 2015-present, 6 model families)
python main.py

# Or run specific steps
python main.py --steps 3 4 5 6 7

# Skip data download (use existing raw data)
python main.py --skip-data
```

### Universe & Date Configuration
```bash
# Full S&P 500 constituents downloaded from GitHub (needs ~8+ GB RAM for processing)
UNIVERSE=sp500 START_DATE=2015-01-01 python scripts/data_collector.py

# Curated 96-symbol universe (default)
UNIVERSE=default START_DATE=2015-01-01 python scripts/data_collector.py

# Custom list
UNIVERSE=AAPL,MSFT,NVDA,SPY python scripts/data_collector.py
```

### Docker (Recommended for Reproducibility)
```bash
docker build -t stock-ml .
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  -e FRED_API_KEY=your_key \
  stock-ml

# Incremental daily run
docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/models:/app/models" \
  stock-ml python main.py --incremental --days 7
```

### Jupyter Notebooks (Interactive Development)
```bash
jupyter lab
# notebooks/01_data_collection.ipynb ... 06_exploratory_analysis.ipynb
# pipeline.ipynb runs the whole project end-to-end
```

---

## Data Sources

| Source | Data | Frequency | Features |
|--------|------|-----------|----------|
| **YFinance** | OHLCV for 96 symbols | Daily | 73 technical indicators |
| **GitHub (S&P 500 constituents)** | 503 tickers for `UNIVERSE=sp500` | Static | Universe selection |
| **FRED (optional)** | 17 macro series | Mixed → Daily (ffill) | Rates, VIX, CPI, Payrolls, M2, Oil, Gold, USD |
| **YFinance fallback** | `^VIX` | Daily | `MACRO_VIX`, `MACRO_VIX_CHANGE` |
| **Derived** | Benchmark, cross-section | Daily | SPY returns |

### Technical Indicators (73 created)
- **Trend**: SMA/EMA (7,14,21,30,50,200), MA_ratio, MACD, ADX/DMI, Aroon, KST
- **Momentum**: RSI (7-50), ROC (1-20), Williams %R, Stochastic
- **Volatility**: ATR, Bollinger Bands (width, position), Rolling Vol (20,50)
- **Volume**: OBV, CMF, Force Index, Volume MA/Ratio

### Macro Indicators
- With FRED: Fed Funds, 2Y/10Y Treasury, yield-curve slopes, VIX, unemployment, CPI,
  industrial production, payrolls, sentiment, M2, WTI, gold, dollar index.
- Without FRED (current run): VIX level and daily change from Yahoo Finance; yield-curve
  columns exist but are empty (`NaN`, later imputed to 0 for models).

---

## Feature Engineering

All features computed **per symbol** to avoid cross-contamination.

| Category | Examples | Purpose |
|----------|----------|---------|
| **Lag Features** | Close_lag_1..5, Volume_lag_1..5 | Temporal context |
| **Rolling Stats** | returns_roll_mean/std/min/max (3,7,14,21,30) | Local distribution |
| **Scaling** | expanding z-score / percentile rank, extreme flags | Causal normalization |
| **Engineered** | Trend_Strength, Oscillator_Spread, Volume_Weighted_RSI, BB_Position, DMI_Confidence, Aroon_Crossover | Signal combination |

**Leakage Prevention**
- Target (`future_returns`, `target`), benchmark columns, and date excluded from features.
- Lag/rolling/scaling operations are grouped by symbol and use only past data
  (no global `bfill`, no full-sample scaling).
- Symbol encoded as a categorical integer.

---

## Modeling

### Models Trained (5 families)
| Model | Type | Key Config |
|-------|------|------------|
| Decision Tree | Tree | max_depth 5-20, GridSearchCV |
| Random Forest | Ensemble | 100 trees, max_depth 5-10 |
| XGBoost | Boosting | 100 rounds, depth 3-6, lr 0.05-0.1 |
| LSTM | Deep Learning | 2-layer, 64 hidden, seq_len=20 |
| GRU | Deep Learning | 2-layer, 64 hidden, seq_len=20 |
| LightGBM (optional) | Boosting | Auto-skipped if the installed `lightgbm`/`pandas` pair is incompatible |

### Training Protocol
- **Split**: 80/20 by date boundary (no date shared between train and test)
- **CV**: TimeSeriesSplit (3 folds) for hyperparameter tuning
- **Target**: 3-class {-1, 0, 1} from 5-day forward return (±2% threshold)
- **Metric**: Weighted F1 (primary), per-class precision/recall, ROC-AUC (Up vs rest)
- **Selection**: Best model by weighted F1 on ONE shared validation window — the
  last 15% of training rows, excluded from fitting every model (trees are also
  grid-searched with TimeSeriesSplit inside the fit portion; deep models use an
  internal split of the fit portion for early stopping). The OOS test set is used
  only for final reporting, never for selection; scores are saved in
  `models/selection_scores.json`.
- **Runtime caps** (for the committed artifacts): 100,000 most recent rows for tree
  models, 20,000 most recent rows for deep models (~18k per-symbol sequences);
  configurable via `MAX_TRAIN_ROWS` and `MAX_DEEP_ROWS`.

### Look-Ahead Safeguards
- Temporal split by date boundary
- Per-symbol causal feature computation (rolling, lag, shift, expanding scaling)
- Causal forward-fill only within each symbol
- Benchmark columns excluded from features
- Portfolio optimization fit on train, evaluated on test
- ALL strategies (vectorized and iterative) form signals after day t's close and
  execute at day t+1's close; trailing stops are checked against the stop set at
  the previous close
- Deep-learning sequences are built strictly within each symbol and scaled with
  train-only statistics; rows whose 5-day horizon has not happened yet carry a
  NaN target and are excluded from training (but retained for live scoring)

---

## Results

### Model Performance (OOS, last 20% of dates)
| Model | Accuracy | Weighted F1 | ROC-AUC (Up) | Precision Up | Recall Up |
|-------|----------|-------------|--------------|--------------|-----------|
| Decision Tree | 0.4664 | 0.4163 | 0.5607 | 0.3504 | 0.1748 |
| Random Forest | 0.4972 | 0.4109 | 0.6122 | 0.4080 | 0.2143 |
| **XGBoost** | **0.4903** | **0.4184** | **0.6024** | **0.4023** | 0.1475 |
| LSTM | 0.4101 | 0.3934 | 0.5829 | 0.3766 | 0.2310 |
| GRU | 0.4359 | 0.4169 | 0.5855 | 0.3980 | 0.2372 |

XGBoost was selected as the best model by weighted F1 on the shared validation
window (see `models/selection_scores.json`). The deep models (LSTM/GRU) trained
without error but underperformed the tree models on this largely tabular feature
set.

### Trading Simulation (OOS: 2024-07-25 → 2026-12-11, 599 trading days)
| Strategy | Total Return | CAGR | Sharpe | Max DD | vs SPY |
|----------|--------------|------|--------|--------|--------|
| sim1_long_only | +57.5% | 21.0% | 0.70 | -37.9% | +23.0% |
| sim2_long_short | +32.6% | 12.6% | 0.51 | -31.7% | -1.9% |
| sim3_iterative | +33.9% | 13.0% | 0.58 | -25.3% | -0.6% |
| **sim4_enhanced** | **+49.8%** | **18.5%** | **0.82** | **-22.4%** | **+15.3%** |
| sim5_regime_normal | +36.8% | 14.1% | 0.64 | -26.9% | +2.3% |
| SPY benchmark | +34.4% | 13.2% | — | — | — |

Strategy definitions:
- `sim1_long_only`: equal-weight long top-5 names with `prob_up > 0.42`.
- `sim2_long_short`: long top-5 `prob_up > 0.42`, short top-5 `prob_down > 0.42`.
- `sim3_iterative`: daily rebalancing, top-5 signals, 0.1% commission.
- `sim4_enhanced`: 0.42 probability floor, RSI < 70, VOLUME_RATIO > 1.0 and
  MACD > 0 entry filters (as of the signal date), 5×ATR trailing stop,
  probability-weighted sizing, max 5 positions.
- `sim5_regime_normal`: same as sim3 but only trades when 15 ≤ VIX ≤ 30.

> These are out-of-sample results on a single bull-market window with a concentrated
> top-5 portfolio. Returns are high and should be treated as illustrative, not as a
> live-trading expectation.

### Portfolio Optimization (OOS)
| Strategy | Total Return | Sharpe | Max DD | Volatility | Top Holdings |
|----------|--------------|--------|--------|------------|--------------|
| Equal Weight | +46.0% | 1.16 | -17.0% | 14.7% | AAPL, ABBV, TMO, TGT, T |
| Inverse Volatility | +41.3% | 1.15 | -15.4% | 13.4% | USMV, XLP, XLV, VTV, EFA |
| Max Sharpe | +45.9% | 0.89 | -16.7% | 20.1% | NVDA, COST, NEM, UNH, LMT |
| **Min Volatility** | **+53.4%** | **1.56** | **-9.6%** | **12.0%** | XLC, VZ, JNJ, WMT, EFA |

---

## Trading Simulation Details

### Metrics Reported
- Total Return, CAGR, Sharpe, Sortino, Max Drawdown, Volatility, Win Rate
- Excess return vs SPY benchmark
- Daily equity curves, position counts

### Realism Features
- All strategies: signals formed after day t's close execute at day t+1's close
- 0.1% commission — per trade in iterative strategies, on daily turnover in
  vectorized strategies (entries and exits both charged)
- ATR-based trailing stop-loss (sim4), checked against the previous close's stop
- Probability-weighted position sizing (sim4)
- Max 5 concurrent positions
- Volatility-regime filter based on VIX (sim5)

### Latest Signals (Step 7)
`scripts/generate_latest_signals.py` ranks the newest prediction date and applies
the sim4 entry filters plus the sim2 short screen, writing
`results/latest_signals.csv` / `.md`: next-day LONG/SHORT candidates with
probabilities, filter pass/fail reasons, and ranks. Research signals only — no
orders are placed.

---

## Portfolio Optimization

Four strategies **fit on the train period only**, evaluated on the held-out test period:

| Strategy | Method | Constraint |
|----------|--------|------------|
| Equal Weight | 1/N | Long-only |
| Inverse Volatility | Risk parity | Long-only |
| Max Sharpe | Mean-variance (SLSQP) | Long-only, max weight 1.0 |
| Min Volatility | Variance minimization (SLSQP) | Long-only |

**No look-ahead**: covariance and expected returns are estimated solely from the
training window.

---

## Exploratory Analysis (Step 6)

Automated diagnosis of prediction quality:

| Analysis | Output |
|----------|--------|
| **By Ticker** | Accuracy, precision/recall Up, probability separation |
| **By Month/Year** | Seasonality patterns |
| **By Regime** | VIX (low/normal/high), yield curve (inverted/normal/steep), volatility quintile |
| **Error Analysis** | False-positive vs true-positive feature comparison, probability distribution |

Outputs: CSV tables + PNG plots in `data/processed/exploratory/`

---

## Automation & Reproducibility

### GitHub Actions
- `.github/workflows/ci.yml` runs the unit test suite on every push/PR.
- `.github/workflows/daily-pipeline.yml` runs on a weekday cron (`06:00 UTC`) and via
  manual dispatch. It runs the tests, restores the cached raw parquet
  (`actions/cache`) so the incremental branch can actually trigger on a fresh
  runner, then either a full pipeline (no cache) or
  `python main.py --incremental --days 7`, saves the refreshed cache, and uploads
  the metrics/plots (including latest signals) as workflow artifacts.

### Cron (Daily Incremental)
```cron
# 6:00 AM daily: fetch last 7 days, retrain, generate signals
0 6 * * 1-5 cd /path/to/project && python main.py --incremental --days 7 >> logs/pipeline.log 2>&1
```

### Tests
```bash
python -m pytest tests -q
```
The suite covers target construction (including NaN labels for the unobservable
horizon), per-symbol lag features, causal rolling features, datetime handling in
the collector, forbidden-feature exclusion in `prepare_data`, per-symbol DL
sequence construction, next-day execution and turnover commission in the
simulator, and latest-signal ranking/filtering.

### Environment Management
- `requirements.txt` pinned versions for the full project
- `requirements-ci.txt` lightweight set used by CI / scheduled runs
- `Dockerfile` for identical container runs
- Non-root user in container
- Persistent volumes for `data/` and `models/`

### Incremental Mode
```bash
python main.py --incremental --days 7
```
1. Loads existing raw data, finds last date
2. Fetches new data from last_date+1 to today
3. Appends, recomputes indicators for new rows
4. Full reprocess → retrain → simulate → optimize → analyze

---

## Project Structure

```
stock-trading-sm-project/
├── main.py                           # Orchestrator (full + incremental)
├── pipeline.ipynb                    # Master notebook (all steps)
├── Dockerfile
├── requirements.txt
├── requirements-ci.txt
├── README.md
├── tests/
│   └── test_pipeline.py
├── .github/workflows/
│   ├── ci.yml                        # Tests on push / PR
│   └── daily-pipeline.yml            # Scheduled incremental run
├── scripts/
│   ├── config.py                     # Paths, logging
│   ├── data_collector.py             # YFinance + optional FRED + indicators
│   ├── data_processor.py             # Clean, target, features, EDA
│   ├── train_ml_models.py            # Model families, CV, predictions
│   ├── simulate_trading.py           # 5 strategies, metrics
│   ├── portfolio_optimization.py     # 4 portfolio methods
│   ├── analyze_predictions.py        # Per-ticker/month/regime analysis
│   └── generate_latest_signals.py    # Next-day signals from latest predictions
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_processing.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_trading_simulation.ipynb
│   ├── 05_portfolio_optimization.ipynb
│   └── 06_exploratory_analysis.ipynb
├── data/
│   ├── raw/                          # Parquet (gitignored)
│   └── processed/                    # Parquet, CSV, plots (gitignored)
├── models/                           # .pkl, metrics JSON (gitignored)
└── results/                          # Committed evidence: metrics, plots, EDA
    ├── data_profile.json
    ├── model_performance.csv
    ├── simulation_summary.csv
    ├── simulation_metrics.json
    ├── portfolio_optimization.json
    ├── latest_signals.csv
    ├── latest_signals.md
    ├── eda/
    └── exploratory/
```

---

## Known Limitations & Future Work

- **Deep models**: LSTM/GRU underperform tree models on this tabular, medium-sized
  dataset; larger sequence samples or architectural changes may help.
- **Class imbalance**: Down recall is low (~0.15 for XGBoost) → try class weights,
  focal loss, or threshold tuning.
- **Non-stationary features**: EMA/MA/OBV levels may memorize price regimes →
  differencing or normalization.
- **Runtime caps**: committed artifacts train tree models on the most recent 100k rows
  and deep models on the most recent 20k rows (~18k per-symbol sequences);
  remove caps for a full run.
- **Scale**: a full S&P 500 run (>1M processed rows) is supported by
  `UNIVERSE=sp500` but needs roughly 8+ GB of free RAM.
- **LightGBM**: optional and skipped in the current environment — GridSearchCV
  fits fail inside the installed `lightgbm` build (`OSError` in
  `LGBM_DatasetSetField`); the other five families train normally. Pin
  `lightgbm==4.1.0` with `pandas==2.1.4` (see `requirements.txt`) to enable it.
- **Transaction costs**: fixed 0.1% → add slippage and market-impact modelling.
- **Alternative data**: news sentiment, options flow, insider transactions.

---

## License

MIT License — feel free to use, modify, distribute.

---

## Citation

If you use this in research, please cite:
```
Stock Trading ML Pipeline, 2026
https://github.com/your-repo/stock-trading-sm-project
```
