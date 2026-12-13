import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import ta
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path
try:
    from fredapi import Fred
    HAS_FRED = True
except ImportError:
    HAS_FRED = False
import os

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_sp500_symbols() -> List[str]:
    """Load current S&P 500 constituents (public CSV) with a safe fallback.

    Using ~500 tickers over ~10 years produces a dataset with >1M records.
    """
    url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
    try:
        constituents = pd.read_csv(url)
        symbols = [str(s).strip() for s in constituents["Symbol"].tolist() if str(s).strip()]
        logger.info(f"Loaded {len(symbols)} S&P 500 symbols")
        return sorted(set(symbols))
    except Exception as e:  # network/offline fallback
        logger.warning(f"Could not load S&P 500 constituents ({e}); falling back to DEFAULT_SYMBOLS")
        return []


class DataCollector:
    """Collect and fetch stock market data from multiple sources"""

    # Curated 96-symbol universe across sectors + factor/sector ETFs
    DEFAULT_SYMBOLS = [
        # Mega-cap Tech
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA',
        # Semiconductors
        'AMD', 'INTC', 'AVGO', 'QCOM', 'MU', 'TXN', 'ADI', 'NXPI',
        # Financials
        'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'USB', 'PNC',
        # Healthcare
        'JNJ', 'PFE', 'UNH', 'ABBV', 'MRK', 'TMO', 'ABT', 'DHR',
        # Consumer Staples/Discretionary
        'PG', 'KO', 'PEP', 'WMT', 'COST', 'HD', 'MCD', 'NKE', 'SBUX', 'TGT',
        # Industrials
        'BA', 'CAT', 'GE', 'HON', 'UPS', 'RTX', 'LMT', 'DE',
        # Energy
        'XOM', 'CVX', 'COP', 'EOG', 'SLB', 'MPC',
        # Utilities/REITs
        'NEE', 'DUK', 'SO', 'D', 'AEP', 'O', 'PLD', 'AMT',
        # Communication/Media
        'DIS', 'NFLX', 'CMCSA', 'VZ', 'T',
        # Materials
        'LIN', 'APD', 'SHW', 'FCX', 'NEM',
        # ETFs (broad market, sectors, factors)
        'SPY', 'QQQ', 'IWM', 'EFA', 'EEM', 'VTI', 'VOO',
        'XLF', 'XLK', 'XLE', 'XLV', 'XLI', 'XLP', 'XLU', 'XLB', 'XLRE', 'XLC',
        # Factor ETFs
        'VTV', 'VUG', 'QUAL', 'MTUM', 'USMV', 'VLUE',
    ]

    def __init__(self, symbols: List[str] = None, start_date: str = '2015-01-01', end_date: str = None):
        """
        Initialize data collector

        Args:
            symbols: List of ticker symbols (default: curated 96-symbol universe)
            start_date: Start date in 'YYYY-MM-DD' format (default: 2015)
            end_date: End date in 'YYYY-MM-DD' format (default: today)
        """
        self.symbols = symbols or self.DEFAULT_SYMBOLS
        # Accept both ISO strings and datetime objects
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date) if end_date else datetime.now()

        # FRED API key from env (optional)
        self.fred_key = os.getenv('FRED_API_KEY')

    def fetch_data(
        self,
        interval: str = '1d',
        features: List[str] = None,
        download_all: bool = False,
        chunk_size: int = 50,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for all symbols using batched downloads.

        Symbols are downloaded in chunks (much faster than one-by-one) and
        reshaped into a long DataFrame with a `symbol` column.
        """
        logger.info(f"Fetching data for {len(self.symbols)} symbols from {self.start_date.date()} to {self.end_date.date()}")

        start = self.start_date.strftime('%Y-%m-%d')
        end = self.end_date.strftime('%Y-%m-%d')

        # yfinance uses '-' instead of '.' in tickers (e.g. BRK.B -> BRK-B)
        yf_to_orig = {s.replace('.', '-'): s for s in self.symbols}
        yf_symbols = list(yf_to_orig.keys())

        all_data = []
        for i in range(0, len(yf_symbols), chunk_size):
            batch = yf_symbols[i:i + chunk_size]
            logger.info(f"Fetching batch {i // chunk_size + 1} ({len(batch)} symbols)")
            try:
                data = yf.download(
                    batch,
                    start=start,
                    end=end,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                    group_by='ticker',
                    threads=True,
                )
            except Exception as e:
                logger.error(f"Batch download failed ({e}); falling back to per-symbol fetch")
                data = None

            for yf_sym in batch:
                orig_sym = yf_to_orig[yf_sym]
                try:
                    if data is None:
                        df = yf.download(orig_sym, start=start, end=end, interval=interval,
                                         auto_adjust=True, progress=False)
                        if isinstance(df.columns, pd.MultiIndex):
                            df.columns = df.columns.get_level_values(0)
                    elif isinstance(data.columns, pd.MultiIndex):
                        if yf_sym not in data.columns.get_level_values(0):
                            continue
                        df = data[yf_sym].dropna(how='all').copy()
                    else:
                        df = data.dropna(how='all').copy()

                    if df is None or df.empty:
                        continue

                    df['symbol'] = orig_sym
                    df.reset_index(inplace=True)
                    all_data.append(df)
                except Exception as e:
                    logger.warning(f"Error processing {orig_sym}: {e}")
                    continue

        if not all_data:
            raise ValueError("No data could be fetched from any symbol")

        combined_df = pd.concat(all_data, ignore_index=True)
        logger.info(f"Combined dataset shape: {combined_df.shape}")

        return combined_df

    def fetch_fred_macro(self) -> pd.DataFrame:
        """
        Fetch macroeconomic indicators from FRED (free API).
        Returns DataFrame with date index and macro columns.
        """
        if not HAS_FRED:
            logger.warning("fredapi not installed. Skipping macro data.")
            return pd.DataFrame()

        if not self.fred_key:
            logger.warning("FRED_API_KEY not set. Skipping macro data. Get free key at https://fred.stlouisfed.org/docs/api/api_key.html")
            return pd.DataFrame()

        logger.info("Fetching macro data from FRED...")
        fred = Fred(api_key=self.fred_key)

        # Key macro series (monthly/quarterly, will be forward-filled to daily)
        series_map = {
            'DFF': 'FED_FUNDS_RATE',           # Federal Funds Rate
            'DGS10': 'TREASURY_10Y',           # 10-Year Treasury
            'DGS2': 'TREASURY_2Y',             # 2-Year Treasury
            'T10Y2Y': 'YIELD_CURVE_10Y_2Y',    # 10Y-2Y Spread
            'T10Y3M': 'YIELD_CURVE_10Y_3M',    # 10Y-3M Spread
            'VIXCLS': 'VIX',                    # VIX Close
            'UNRATE': 'UNEMPLOYMENT_RATE',      # Unemployment Rate
            'CPIAUCSL': 'CPI',                  # CPI
            'INDPRO': 'INDUSTRIAL_PROD',        # Industrial Production
            'PAYEMS': 'NONFARM_PAYROLLS',       # Nonfarm Payrolls
            'UMCSENT': 'CONSUMER_SENTIMENT',    # UMich Consumer Sentiment
            'M2SL': 'M2_MONEY_SUPPLY',          # M2 Money Supply
            'DCOILWTICO': 'WTI_OIL',            # WTI Crude Oil
            'GOLDAMGBD228NLBM': 'GOLD',         # Gold Price
            'DEXUSEU': 'USD_EUR',               # USD/EUR
            'DTWEXBGS': 'DOLLAR_INDEX',         # Trade Weighted Dollar Index
        }

        macro_data = {}
        for fred_id, col_name in series_map.items():
            try:
                series = fred.get_series(fred_id, observation_start=self.start_date, observation_end=self.end_date)
                if not series.empty:
                    macro_data[col_name] = series
                    logger.info(f"Fetched {col_name} ({fred_id}): {len(series)} observations")
            except Exception as e:
                logger.warning(f"Could not fetch {fred_id}: {e}")

        if not macro_data:
            return pd.DataFrame()

        macro_df = pd.DataFrame(macro_data)
        macro_df.index = pd.to_datetime(macro_df.index)
        macro_df = macro_df.sort_index()

        # Resample to daily frequency and forward-fill (macro data is lower freq)
        macro_df = macro_df.resample('D').ffill()

        # Calculate derived features
        macro_df['YIELD_CURVE_SLOPE'] = macro_df['TREASURY_10Y'] - macro_df['TREASURY_2Y']
        macro_df['REAL_RATE_10Y'] = macro_df['TREASURY_10Y'] - macro_df['CPI'].pct_change(252) * 100
        macro_df['VIX_CHANGE'] = macro_df['VIX'].pct_change()
        macro_df['DOLLAR_CHANGE'] = macro_df['DOLLAR_INDEX'].pct_change()
        macro_df['OIL_CHANGE'] = macro_df['WTI_OIL'].pct_change()
        macro_df['GOLD_CHANGE'] = macro_df['GOLD'].pct_change()

        logger.info(f"Macro data shape after resample: {macro_df.shape}")
        return macro_df

    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators for feature engineering.

        Indicators are computed *within each symbol* so rolling windows never
        bleed across tickers (which would contaminate neighbours).

        Args:
            df: DataFrame with price data

        Returns:
            DataFrame with calculated indicators
        """
        logger.info("Calculating technical indicators (per symbol)")

        if 'symbol' in df.columns:
            parts = [
                self._calculate_indicators_single(group)
                for _, group in df.groupby('symbol', sort=False)
            ]
            result_df = pd.concat(parts, ignore_index=True)
        else:
            result_df = self._calculate_indicators_single(df)

        logger.info(f"Created {len(result_df.columns)} columns including technical indicators")
        return result_df

    def _calculate_indicators_single(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute indicators for a single symbol's time series."""
        result_df = df.copy()

        # Price-based indicators
        result_df['returns'] = result_df['Close'].pct_change()
        result_df['log_returns'] = np.log(result_df['Close'] / result_df['Close'].shift(1))

        # Moving averages
        for window in [7, 14, 21, 30, 50, 200]:
            sma_indicator = ta.trend.SMAIndicator(
                close=result_df['Close'],
                window=window
            )
            result_df[f'MA_{window}'] = sma_indicator.sma_indicator()

            ema_indicator = ta.trend.EMAIndicator(
                close=result_df['Close'],
                window=window
            )
            result_df[f'EMA_{window}'] = ema_indicator.ema_indicator()

            rsi_indicator = ta.momentum.RSIIndicator(
                close=result_df['Close'],
                window=window
            )
            result_df[f'RSI_{window}'] = rsi_indicator.rsi()

            result_df[f'MA_ratio_{window}'] = result_df[f'Close'] / result_df[f'MA_{window}']

        # Volatility indicators
        result_df['ROLLING_VOL_20'] = result_df['returns'].rolling(20).std()
        result_df['ROLLING_VOL_50'] = result_df['returns'].rolling(50).std()

        # Bollinger Bands
        bb_indicator = ta.volatility.BollingerBands(
            close=result_df['Close'],
            window=20,
            window_dev=2
        )
        result_df['BB_HIGH'] = bb_indicator.bollinger_hband()
        result_df['BB_LOW'] = bb_indicator.bollinger_lband()
        result_df['BB_MID'] = bb_indicator.bollinger_mavg()
        result_df['BOLLINGER_BAND'] = (result_df['Close'] - result_df['BB_MID']) / (result_df['BB_HIGH'] - result_df['BB_LOW'])


        # Momentum indicators
        for period in [1, 2, 3, 5, 10, 20]:
            roc_indicator = ta.momentum.ROCIndicator(
                close=result_df['Close'],
                window=period
            )
            result_df[f'ROC_{period}'] = roc_indicator.roc()

        # ATR for volatility measurement
        atr_indicator = ta.volatility.AverageTrueRange(
            high=result_df['High'],
            low=result_df['Low'],
            close=result_df['Close'],
            window=14
        )
        result_df['ATR'] = atr_indicator.average_true_range()


        # Volume indicators
        # Calculate moving average for volume comparison
        sma_vol_20 = ta.trend.SMAIndicator(
            close=result_df['Volume'],
            window=20
        )
        sma_vol_50 = ta.trend.SMAIndicator(
            close=result_df['Volume'],
            window=50
        )
        result_df['VOLUME_MA_20'] = sma_vol_20.sma_indicator()
        result_df['VOLUME_MA_50'] = sma_vol_50.sma_indicator()
        result_df['VOLUME_DIFF'] = result_df['Volume'].values - result_df['VOLUME_MA_20'].values
        result_df['VOLUME_RATIO'] = result_df['Volume'] / result_df['VOLUME_MA_20']


        # MACD - Many models including momentum
        macd = ta.trend.MACD(
            close=result_df['Close'],
            window_fast=12,
            window_slow=26,
            window_sign=9
        )
        result_df['MACD'] = macd.macd()
        result_df['MACD_signal'] = macd.macd_signal()
        result_df['MACD_diff'] = macd.macd_diff()


        # Oscillators
        rsi = ta.momentum.RSIIndicator(
            close=result_df['Close'],
            window=14
        )
        result_df['RSI'] = rsi.rsi()

        kst = ta.trend.KSTIndicator(
            close=result_df['Close'],
            roc1=10,
            roc2=15,
            roc3=20,
            roc4=30
        )
        result_df['KST'] = kst.kst()
        result_df['KST_signal'] = kst.kst_sig()

        # Chaikin Money Flow (CMF)
        cmf = ta.volume.ChaikinMoneyFlowIndicator(
            high=result_df['High'],
            low=result_df['Low'],
            close=result_df['Close'],
            volume=result_df['Volume']
        )
        result_df['CMF'] = cmf.chaikin_money_flow()

        # On-Balance Volume (OBV)
        obv = ta.volume.OnBalanceVolumeIndicator(
            close=result_df['Close'],
            volume=result_df['Volume']
        )
        result_df['OBV'] = obv.on_balance_volume()

        # Force Index
        result_df['Force_Index'] = ta.volume.force_index(
            close=result_df['Close'],
            volume=result_df['Volume']
        )

        # Rate of Change (ROC) from ta library
        roc = ta.momentum.ROCIndicator(
            close=result_df['Close'],
            window=14
        )
        result_df['ROC_14'] = roc.roc()

        # Williams %R
        williams_r = ta.momentum.WilliamsRIndicator(
            high=result_df['High'],
            low=result_df['Low'],
            close=result_df['Close'],
            lbp=14
        )
        result_df['Williams_R'] = williams_r.williams_r()

        # Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(
            high=result_df['High'],
            low=result_df['Low'],
            close=result_df['Close'],
            window=14,
            smooth_window=3
        )
        result_df['Stoch_K'] = stoch.stoch()
        result_df['Stoch_D'] = stoch.stoch_signal()

        # DMI indicators (using ADXIndicator which provides DMI +/- and ADX)
        adx = ta.trend.ADXIndicator(
            high=result_df['High'],
            low=result_df['Low'],
            close=result_df['Close'],
            window=14
        )
        result_df['DMI_plus'] = adx.adx_pos()
        result_df['DMI_minus'] = adx.adx_neg()
        result_df['ADX'] = adx.adx()

        # Aroon indicators
        aroon = ta.trend.AroonIndicator(
            high=result_df['High'],
            low=result_df['Low'],
            window=25
        )
        result_df['Aroon_Up'] = aroon.aroon_up()
        result_df['Aroon_Down'] = aroon.aroon_down()

        # Bollinger Bands (more detailed)
        bb = ta.volatility.BollingerBands(
            close=result_df['Close'],
            window=20,
            window_dev=2
        )
        result_df['BB_upper'] = bb.bollinger_hband()
        result_df['BB_middle'] = bb.bollinger_mavg()
        result_df['BB_lower'] = bb.bollinger_lband()
        result_df['BB_width'] = bb.bollinger_wband()

        # Purchase Power Parity slope (simplified)
        result_df['PPP_slope'] = np.polyfit(range(len(result_df['Close'])), result_df['Close'], 1)[0]

        logger.info(f"Created {len(result_df.columns)} columns including technical indicators")

        return result_df

    def calculate_market_factors(self, df: pd.DataFrame, benchmark_symbol: str) -> pd.DataFrame:
        """
        Calculate market-wide factors and correlations

        Args:
            df: Price data DataFrame
            benchmark_symbol: S&P 500 ticker symbol

        Returns:
            DataFrame with market factors
        """
        logger.info(f"Calculating market factors vs {benchmark_symbol}")

        try:
            bench = yf.download(
                benchmark_symbol,
                start=self.start_date,
                end=self.end_date,
                interval='1d',
                auto_adjust=True,
                progress=False,
            )

            if bench is None or bench.empty:
                logger.warning(f"No benchmark data found for {benchmark_symbol}")
                return df

            if isinstance(bench.columns, pd.MultiIndex):
                bench.columns = bench.columns.get_level_values(0)

            bench = bench.reset_index()
            date_col = 'Date' if 'Date' in bench.columns else bench.columns[0]
            bench = bench[[date_col, 'Close']].rename(
                columns={date_col: 'Date', 'Close': 'BENCHMARK_Close'}
            )
            bench['BENCHMARK_returns'] = bench['BENCHMARK_Close'].pct_change()
            bench['BENCHMARK_log_returns'] = np.log(
                bench['BENCHMARK_Close'] / bench['BENCHMARK_Close'].shift(1)
            )

            left = df.copy()
            if 'date' in left.columns and 'Date' not in left.columns:
                left = left.rename(columns={'date': 'Date'})
            left['Date'] = pd.to_datetime(left['Date']).dt.tz_localize(None)
            bench['Date'] = pd.to_datetime(bench['Date']).dt.tz_localize(None)

            left = left.merge(bench, on='Date', how='left')
            left['MARKET_beta'] = left['returns'] / left['BENCHMARK_returns'].replace(0, np.nan)
            left['CROSS_RETURN'] = left['returns'] - left['BENCHMARK_returns']
            df = left

        except Exception as e:
            logger.warning(f"Could not calculate market factors: {str(e)}")

        logger.info("Market factors calculated")

        return df

    def _fetch_vix(self) -> Optional[pd.DataFrame]:
        """Fetch CBOE VIX via yfinance as a macro fallback for regime filters."""
        try:
            vix = yf.download(
                '^VIX',
                start=self.start_date.strftime('%Y-%m-%d'),
                end=self.end_date.strftime('%Y-%m-%d'),
                interval='1d',
                auto_adjust=True,
                progress=False,
            )
            if vix is None or vix.empty:
                return None
            if isinstance(vix.columns, pd.MultiIndex):
                vix.columns = vix.columns.get_level_values(0)
            vix = vix.reset_index()
            date_col = 'Date' if 'Date' in vix.columns else vix.columns[0]
            out = vix[[date_col, 'Close']].rename(columns={date_col: 'Date', 'Close': 'MACRO_VIX'})
            out['Date'] = pd.to_datetime(out['Date']).dt.tz_localize(None)
            out['MACRO_VIX_CHANGE'] = out['MACRO_VIX'].pct_change()
            logger.info(f"Fetched VIX fallback: {len(out)} rows")
            return out
        except Exception as e:
            logger.warning(f"Could not fetch VIX fallback: {e}")
            return None

    def calculate_macro_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate macroeconomic factors from FRED data (real data, not placeholders)

        Args:
            df: Price data DataFrame

        Returns:
            DataFrame with macro factors merged
        """
        logger.info("Fetching and merging FRED macro factors...")

        macro_df = self.fetch_fred_macro()

        if macro_df.empty:
            logger.warning("No FRED macro data. Falling back to ^VIX (yfinance) for regime features.")
            left = df.copy()
            if 'date' in left.columns and 'Date' not in left.columns:
                left = left.rename(columns={'date': 'Date'})
            left['Date'] = pd.to_datetime(left['Date']).dt.tz_localize(None)

            vix_df = self._fetch_vix()
            if vix_df is not None and not vix_df.empty:
                left = left.merge(vix_df, on='Date', how='left')
                # Causal fill only: forward-fill within symbol, never copy
                # a future VIX value into an earlier row.
                left = left.sort_values(['symbol', 'Date']) if 'symbol' in left.columns else left.sort_values('Date')
                if 'symbol' in left.columns:
                    left['MACRO_VIX'] = left.groupby('symbol')['MACRO_VIX'].ffill()
                    left['MACRO_VIX_CHANGE'] = left.groupby('symbol')['MACRO_VIX_CHANGE'].ffill()
                else:
                    left['MACRO_VIX'] = left['MACRO_VIX'].ffill()
                    left['MACRO_VIX_CHANGE'] = left['MACRO_VIX_CHANGE'].ffill()
            else:
                left['MACRO_VIX'] = np.nan
                left['MACRO_VIX_CHANGE'] = np.nan

            # Ensure all expected macro columns exist so downstream code is safe
            for col in [
                'MACRO_FED_FUNDS_RATE', 'MACRO_TREASURY_10Y', 'MACRO_TREASURY_2Y',
                'MACRO_YIELD_CURVE_10Y_2Y', 'MACRO_YIELD_CURVE_10Y_3M',
                'MACRO_UNEMPLOYMENT_RATE', 'MACRO_CPI', 'MACRO_INDUSTRIAL_PROD',
                'MACRO_NONFARM_PAYROLLS', 'MACRO_CONSUMER_SENTIMENT', 'MACRO_M2_MONEY_SUPPLY',
                'MACRO_WTI_OIL', 'MACRO_GOLD', 'MACRO_USD_EUR', 'MACRO_DOLLAR_INDEX',
                'MACRO_YIELD_CURVE_SLOPE', 'MACRO_REAL_RATE_10Y',
                'MACRO_DOLLAR_CHANGE', 'MACRO_OIL_CHANGE', 'MACRO_GOLD_CHANGE',
            ]:
                if col not in left.columns:
                    left[col] = np.nan
            return left

        # Merge macro data (forward-filled to daily) with price data
        left = df.copy()
        if 'date' in left.columns and 'Date' not in left.columns:
            left = left.rename(columns={'date': 'Date'})
        left['Date'] = pd.to_datetime(left['Date']).dt.tz_localize(None)

        macro_df = macro_df.reset_index()
        macro_df = macro_df.rename(columns={'index': 'Date'})
        macro_df['Date'] = pd.to_datetime(macro_df['Date']).dt.tz_localize(None)

        # Merge on date
        merged = left.merge(macro_df, on='Date', how='left')

        # Forward fill any remaining NaN (weekends/holidays)
        macro_cols = [c for c in merged.columns if c.startswith('MACRO_') or c in [
            'FED_FUNDS_RATE', 'TREASURY_10Y', 'TREASURY_2Y', 'YIELD_CURVE_10Y_2Y', 'YIELD_CURVE_10Y_3M',
            'VIX', 'UNEMPLOYMENT_RATE', 'CPI', 'INDUSTRIAL_PROD', 'NONFARM_PAYROLLS',
            'CONSUMER_SENTIMENT', 'M2_MONEY_SUPPLY', 'WTI_OIL', 'GOLD', 'USD_EUR', 'DOLLAR_INDEX',
            'YIELD_CURVE_SLOPE', 'REAL_RATE_10Y', 'VIX_CHANGE', 'DOLLAR_CHANGE', 'OIL_CHANGE', 'GOLD_CHANGE'
        ]]
        for col in macro_cols:
            if col in merged.columns:
                # Forward-fill only (within symbol when available). Leading
                # NaNs stay NaN and are imputed causally downstream.
                if 'symbol' in merged.columns:
                    merged[col] = merged.groupby('symbol')[col].ffill()
                else:
                    merged[col] = merged[col].ffill()

        # Prefix macro columns for clarity
        rename_map = {}
        for col in macro_cols:
            if col in merged.columns and not col.startswith('MACRO_'):
                rename_map[col] = f'MACRO_{col}'
        merged = merged.rename(columns=rename_map)

        logger.info(f"Merged {len(rename_map)} macro factors")
        return merged

    def _calculate_rsi(self, series: pd.Series, window: int) -> pd.Series:
        """Calculate RSI indicator"""
        delta = series.diff()

        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()

        rs = gain / loss.replace(0, 1)
        return 100 - (100 / (1 + rs))

    def get_feature_list(self) -> List[str]:
        """Get comprehensive list of features available in the data"""
        return [
            'Open', 'High', 'Low', 'Close', 'Volume',
            'returns', 'log_returns',
            'MA_7', 'MA_14', 'MA_21', 'MA_30', 'MA_50', 'MA_200',
            'EMA_7', 'EMA_14', 'EMA_21', 'EMA_30', 'EMA_50', 'EMA_200',
            f'RSI_7', f'RSI_14', f'RSI_21', f'RSI_30', f'RSI_50',
            f'MA_ratio_7', f'MA_ratio_14', f'MA_ratio_21', f'MA_ratio_30', f'MA_ratio_50',
            'ROLLING_VOL_20', 'ROLLING_VOL_50',
            'BOLLINGER_BAND',
            f'ROC_1', f'ROC_2', f'ROC_3', f'ROC_5', f'ROC_10', f'ROC_20',
            'ATR',
            'VOLUME_MA_20', 'VOLUME_MA_50', 'VOLUME_DIFF', 'VOLUME_RATIO',
            'MACD', 'MACD_signal', 'MACD_diff',
            'RSI', 'KST', 'KST_signal',
            'CMF', 'OBV', 'Force_Index',
            'ROC_14',
            'Williams_R',
            'Stoch_K', 'Stoch_D',
            'DMI_plus', 'DMI_minus', 'ADX',
            'Aroon_Up', 'Aroon_Down',
            'BB_upper', 'BB_middle', 'BB_lower', 'BB_width',
            'PPP_slope',
            'BENCHMARK_Close', 'BENCHMARK_returns', 'BENCHMARK_log_returns',
            'MARKET_beta', 'CROSS_RETURN',
            # Macro factors (from FRED)
            'MACRO_FED_FUNDS_RATE', 'MACRO_TREASURY_10Y', 'MACRO_TREASURY_2Y',
            'MACRO_YIELD_CURVE_10Y_2Y', 'MACRO_YIELD_CURVE_10Y_3M',
            'MACRO_VIX', 'MACRO_UNEMPLOYMENT_RATE', 'MACRO_CPI',
            'MACRO_INDUSTRIAL_PROD', 'MACRO_NONFARM_PAYROLLS',
            'MACRO_CONSUMER_SENTIMENT', 'MACRO_M2_MONEY_SUPPLY',
            'MACRO_WTI_OIL', 'MACRO_GOLD', 'MACRO_DOLLAR_INDEX',
            'MACRO_YIELD_CURVE_SLOPE', 'MACRO_REAL_RATE_10Y',
            'MACRO_VIX_CHANGE', 'MACRO_DOLLAR_CHANGE', 'MACRO_OIL_CHANGE', 'MACRO_GOLD_CHANGE',
        ]


if __name__ == "__main__":
    # Universe selection: S&P 500 by default (>1M rows over ~10y), with
    # env overrides so the pipeline is configurable without editing code.
    #   UNIVERSE=default        -> curated 96-symbol DEFAULT_SYMBOLS
    #   UNIVERSE=AAPL,MSFT,...  -> explicit comma separated list
    #   START_DATE=2015-01-01   -> history start
    universe = os.getenv('UNIVERSE', 'sp500').strip().lower()
    if universe in ('sp500', 's&p500', 'sp-500'):
        symbols = load_sp500_symbols() or DataCollector.DEFAULT_SYMBOLS
    elif universe == 'default':
        symbols = DataCollector.DEFAULT_SYMBOLS
    else:
        symbols = [s.strip() for s in universe.split(',') if s.strip()]

    start_date = os.getenv('START_DATE', '2015-01-01')
    end_date = os.getenv('END_DATE') or datetime.now().strftime('%Y-%m-%d')

    logger.info(f"Universe: {len(symbols)} symbols | {start_date} -> {end_date}")

    collector = DataCollector(symbols, start_date, end_date)
    df = collector.fetch_data(interval='1d')

    # Add technical indicators (computed per symbol inside the method)
    df = collector.calculate_technical_indicators(df)

    # Add S&P 500 benchmark factors
    df = collector.calculate_market_factors(df, 'SPY')

    # Add macro factors (FRED, with ^VIX fallback for regimes)
    df = collector.calculate_macro_factors(df)

    # Save results
    from config import RAW_DIR

    output_dir = RAW_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_dir / "stock_data.parquet")
    print(f"Data saved to {output_dir / 'stock_data.parquet'}")
    print(f"Rows: {len(df):,} | Symbols: {df['symbol'].nunique()} | Columns: {len(df.columns)}")