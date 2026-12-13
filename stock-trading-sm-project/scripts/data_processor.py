import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from datetime import datetime
import logging
from pathlib import Path
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.impute import SimpleImputer
import ta
from scipy import stats
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataProcessor:
    """Process and engineer features for ML models"""

    def __init__(self):
        """Initialize feature engineering processors"""

        # Price scalers
        self.price_scalers = {}
        self.vol_scalers = {}
        self.momentum_scalers = {}

        # For model-specific preprocessing
        self.feature_scaler = StandardScaler(with_mean=False)

    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load preprocessed data

        Args:
            file_path: Path to the data file

        Returns:
            DataFrame with all features
        """
        logger.info(f"Loading data from {file_path}")

        if not Path(file_path).exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        df = pd.read_parquet(file_path)

        logger.info(f"Loaded data with shape: {df.shape}")
        logger.info(f"Dataset columns: {len(df.columns)}")

        # Ensure correct date index
        if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        return df

    def prepare_target_variable(
        self,
        df: pd.DataFrame,
        target_horizon: int = 5,
        upsample_threshold: float = 0.02
    ) -> pd.DataFrame:
        """
        Prepare target variable (future returns)

        Rows whose future horizon is not observable yet (the last
        ``target_horizon`` rows of each series) keep ``future_returns`` as
        NaN and receive a NaN target. They must be excluded from training
        and EDA, but are retained in the processed file so the newest rows
        can still be scored for live signals. Training code drops NaN
        targets; labelling them Hold would fabricate training examples.

        Args:
            df: DataFrame with price data
            target_horizon: Number of days ahead to predict
            upsample_threshold: Minimum return percentage to label as 'UP'

        Returns:
            DataFrame with target variable
        """
        logger.info(f"Preparing target variable for horizon: {target_horizon} days")

        df = df.copy()
        df['future_returns'] = df['Close'].pct_change(target_horizon).shift(-target_horizon)

        # Create labels
        df['target'] = np.where(
            df['future_returns'] > upsample_threshold,
            1,  # Up
            np.where(
                df['future_returns'] < -upsample_threshold,
                -1,  # Down
                0   # Hold
            )
        )

        # Also keep continuous target for regression
        df['continuous_target'] = df['future_returns']

        # Unobservable horizon -> unlabelled, not Hold. NaN comparisons in
        # the np.where above would otherwise silently produce 0.
        df.loc[df['future_returns'].isna(), 'target'] = np.nan
        df['target'] = df['target'].astype(float)

        logger.info("Target distribution:")
        logger.info(df['target'].value_counts(normalize=True))
        logger.info(f"Class imbalance ratio: {df['target'].value_counts()[1] / df['target'].value_counts()[-1]:.4f}")

        return df

    def add_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add sentiment-based features (simplified placeholders)
        In a full implementation, this would integrate:
        - Social media sentiment (Twitter, Reddit)
        - News sentiment analysis
        - Analyst ratings
        - Financial news sentiment

        Args:
            df: DataFrame
            Returns:
                DataFrame with sentiment features
        """
        logger.info("Adding sentiment features")

        # Generate synthetic sentiment based on recent price movement
        df['Simple_Sentiment_Volatility'] = (
            df['returns'].rolling(10).std() * df['returns'].rolling(20).mean()
        )

        # Generate synthetic news sentiment based on returns
        df['News_Sentiment_Score'] = np.where(
            df['returns'] > 0,
            df['returns'] * np.random.uniform(0.8, 1.2, size=len(df)),
            -df['returns'] * np.random.uniform(0.8, 1.2, size=len(df))
        )

        # Analyst target prices placeholder
        df['Analyst_Target_Pct_Bias'] = df['Close'].pct_change(20) * np.random.uniform(0.7, 1.3, size=len(df))

        # Analyst sentiment score based on recent returns
        df['Analyst_Sentiment_Score'] = (
            df['returns'].rolling(5).mean() *
            df['returns'].rolling(20).std() *
            np.random.uniform(0.5, 1.5, size=len(df))
        )

        logger.info("Sentiment features added")

        return df

    def create_lag_features(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        max_lag: int = 5
    ) -> pd.DataFrame:
        """
        Create lagged features for time series context

        Args:
            df: DataFrame
            feature_cols: List of features to lag
            max_lag: Maximum lag period

        Returns:
            DataFrame with lagged features
        """
        logger.info(f"Creating lag features for {len(feature_cols)} features with max lag {max_lag}")

        df = df.copy()
        feature_cols = [c for c in feature_cols if c in df.columns]

        for lag in range(1, max_lag + 1):
            if 'symbol' in df.columns:
                # shift within each symbol so lags never cross symbol boundaries
                lag_df = df.groupby('symbol', sort=False)[feature_cols].shift(lag)
            else:
                lag_df = df[feature_cols].shift(lag)
            lag_df = lag_df.add_suffix(f'_lag_{lag}')
            df = pd.concat([df, lag_df], axis=1)

        lagged_cols = [col for lag in range(1, max_lag + 1) for col in df.columns if f'_lag_{lag}' in col]

        logger.info(f"Created {len(lagged_cols)} lagged features")

        return df

    def create_rolling_features(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        windows: List[int] = [3, 7, 14, 21, 30]
    ) -> pd.DataFrame:
        """
        Create rolling window features

        Args:
            df: DataFrame
            feature_cols: List of features to create windows for
            windows: List of window sizes

        Returns:
            DataFrame with rolling features
        """
        logger.info(f"Creating rolling features for {len(feature_cols)} features")

        df = df.copy()
        has_symbol = 'symbol' in df.columns
        grp = df.groupby('symbol', sort=False) if has_symbol else None

        def _roll(col: str, window: int, how: str) -> pd.Series:
            """Causal rolling stat, computed within each symbol when available."""
            if grp is not None:
                return grp[col].transform(lambda x: getattr(x.rolling(window), how)())
            return getattr(df[col].rolling(window), how)()

        # Create rolling statistics for key features
        key_features = [c for c in ['returns', 'Volume', 'RSI', 'MACD', 'ADX', 'BB_width'] if c in df.columns]

        for window in windows:
            for feature in key_features:
                df[f'{feature}_roll_mean_{window}'] = _roll(feature, window, 'mean')
                df[f'{feature}_roll_std_{window}'] = _roll(feature, window, 'std')
                df[f'{feature}_roll_min_{window}'] = _roll(feature, window, 'min')
                df[f'{feature}_roll_max_{window}'] = _roll(feature, window, 'max')

        # Normalized price features (per symbol)
        if 'Close' in df.columns:
            for window in windows:
                if grp is not None:
                    roll_mean = grp['Close'].transform(lambda x: x.rolling(window).mean())
                    roll_min = grp['Close'].transform(lambda x: x.rolling(window).min())
                    roll_max = grp['Close'].transform(lambda x: x.rolling(window).max())
                else:
                    roll_mean = df['Close'].rolling(window).mean()
                    roll_min = df['Close'].rolling(window).min()
                    roll_max = df['Close'].rolling(window).max()
                df[f'Close_norm_roll_{window}'] = roll_mean / df['Close']
                df[f'Close_roll_adr_{window}'] = (roll_max - roll_min) / roll_mean

        # Volume ratio rolling features
        if 'VOLUME_RATIO' in df.columns:
            for window in windows:
                df[f'Volume_ratio_roll_mean_{window}'] = _roll('VOLUME_RATIO', window, 'mean')
                df[f'Volume_ratio_roll_std_{window}'] = _roll('VOLUME_RATIO', window, 'std')

        logger.info("Rolling features created")

        return df

    def create_future_comparison_features(
        self,
        df: pd.DataFrame,
        feature_cols: List[str]
    ) -> pd.DataFrame:
        """
        Create features that compare different timeframes

        Args:
            df: DataFrame
            feature_cols: List of features

        Returns:
            DataFrame with comparison features
        """
        logger.info("Creating future comparison features")

        df = df.copy()

        # Multi-timeframe indicators
        for feature in feature_cols:
            if feature in df.columns:
                df[f'{feature}_5d_shift'] = df[feature].shift(5)
                df[f'{feature}_10d_shift'] = df[feature].shift(10)
                df[f'{feature}_20d_shift'] = df[feature].shift(20)

        # Price momentum across timeframes
        if 'Close' in df.columns:
            df['MA_5_cross_MA_20'] = (
                df['MA_5'] - df['MA_20']
            ) / df['MA_20']
            df['MA_10_cross_MA_50'] = (
                df['MA_10'] - df['MA_50']
            ) / df['MA_50']

        logger.info("Future comparison features created")

        return df

    def add_scaling_features(
        self,
        df: pd.DataFrame,
        numeric_cols: List[str] = None,
        percentile: Tuple[float, float] = (1, 99)
    ) -> pd.DataFrame:
        """
        Add percentile-based scaling features

        Args:
            df: DataFrame
            numeric_cols: List of numeric columns to scale
            percentile: Percentiles to use for scaling

        Returns:
            DataFrame with scaling features
        """
        logger.info("Adding percentile-based scaling features")

        df = df.copy()
        df = df.sort_values(['symbol', 'date']) if {'symbol', 'date'}.issubset(df.columns) else df

        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        has_symbol = 'symbol' in df.columns
        grp = df.groupby('symbol', sort=False) if has_symbol else None

        def _expanding(col: str, how: str) -> pd.Series:
            """Causal expanding statistic (uses only past data) within each symbol."""
            if grp is not None:
                return grp[col].transform(lambda x: getattr(x.expanding(min_periods=1), how)())
            return getattr(df[col].expanding(min_periods=1), how)()

        for col in numeric_cols:
            if col not in df.columns or col in ['symbol', 'target', 'continuous_target', 'future_returns']:
                continue
            try:
                exp_mean = _expanding(col, 'mean')
                exp_std = _expanding(col, 'std').replace(0, np.nan)

                # Robust causal z-score
                df[f'{col}_zscore'] = (df[col] - exp_mean) / exp_std

                # Causal min-max percentile-like position (0-100)
                exp_min = _expanding(col, 'min')
                exp_max = _expanding(col, 'max')
                span = (exp_max - exp_min).replace(0, np.nan)
                df[f'{col}_percentile'] = ((df[col] - exp_min) / span * 100).clip(1, 99)

                # Boolean features for extreme values vs causal mean/std
                df[f'{col}_is_high_99'] = (df[col] > (exp_mean + 2 * exp_std)).astype(float)
                df[f'{col}_is_low_1'] = (df[col] < (exp_mean - 2 * exp_std)).astype(float)
            except Exception as e:
                logger.warning(f"Could not create scaling features for {col}: {str(e)}")

        logger.info("Scaling features added")

        return df

    def create_engineering_features(
        self,
        df: pd.DataFrame,
        feature_cols: List[str] = None
    ) -> pd.DataFrame:
        """
        Create engineered features combining multiple indicators

        Args:
            df: DataFrame
            feature_cols: List of features to use

        Returns:
            DataFrame with engineered features
        """
        logger.info("Creating engineering features")

        df = df.copy()
        has_symbol = 'symbol' in df.columns

        def _roll(col: str, window: int, how: str) -> pd.Series:
            """Causal rolling stat computed per symbol to avoid cross-symbol bleed."""
            if has_symbol:
                return df.groupby('symbol', sort=False)[col].transform(
                    lambda x: getattr(x.rolling(window), how)()
                )
            return getattr(df[col].rolling(window), how)()

        # Trend strength indicator
        if all(col in df.columns for col in ['ADX', 'MACD', 'returns']):
            df['Trend_Strength'] = df['ADX'] * df['returns'].abs()
            df['Momentum_Scan'] = df['MACD'] * df['returns'].abs()

        # Volatility regimes with volume
        if 'ROLLING_VOL_20' in df.columns and 'VOLUME_RATIO' in df.columns:
            df['Vol_regime'] = (df['ROLLING_VOL_20'] / _roll('Volume', 50, 'mean')) * df['VOLUME_RATIO']

        # Oscillator convergence (RSI relative to MACD)
        if 'RSI' in df.columns and 'MACD' in df.columns:
            df['Oscillator_Spread'] = df['RSI'] * df['MACD']

        # Volume-weighted technicals
        if all(col in df.columns for col in ['RSI', 'Volume', 'VOLUME_RATIO']):
            df['Volume_Weighted_RSI'] = df['RSI'] * df['VOLUME_RATIO']

        # Bollinger Band position relative to price
        if all(col in df.columns for col in ['BB_upper', 'BB_lower', 'Close']):
            df['BB_Position'] = (
                df['Close'] - df['BB_lower']
            ) / (df['BB_upper'] - df['BB_lower'])

        # KST confirmation
        if all(col in df.columns for col in ['KST', 'KST_signal']):
            df['KST_Confirmation'] = df['KST'] - df['KST_signal']

        # Aroon crossover
        if all(col in df.columns for col in ['Aroon_Up', 'Aroon_Down']):
            df['Aroon_Crossover'] = df['Aroon_Up'] - df['Aroon_Down']

        # DMI confirmation
        if all(col in df.columns for col in ['DMI_plus', 'DMI_minus']):
            df['DMI_Confidence'] = df['DMI_plus'] / (df['DMI_plus'] + df['DMI_minus'])

        # CMF + OBV trend following indicator
        if all(col in df.columns for col in ['CMF', 'OBV']):
            df['Flow_Trend'] = df['CMF'] * df['OBV']

        # COMBO momentum (RSI + Kiểm nhị giác)
        if all(col in df.columns for col in ['RSI', 'MACD_diff']):
            df['Combo_Momentum'] = df['RSI'] + df['MACD_diff']

        # High-Low range compression indicator
        if all(col in df.columns for col in ['High', 'Low', 'Close']):
            span = 14
            hi = _roll('High', span, 'max')
            lo = _roll('Low', span, 'min')
            df['HL_Compression'] = (hi - lo) / _roll('Close', span, 'mean')

        # Causal VWAP deviation (replaces broken resample-based placeholder)
        if all(col in df.columns for col in ['High', 'Low', 'Close', 'Volume']):
            typical = (df['High'] + df['Low'] + df['Close']) / 3.0
            tmp = typical * df['Volume']
            if has_symbol:
                pv = tmp.groupby(df['symbol'], sort=False).transform(lambda x: x.rolling(14).sum())
                vol = df.groupby('symbol', sort=False)['Volume'].transform(lambda x: x.rolling(14).sum())
            else:
                pv = tmp.rolling(14).sum()
                vol = df['Volume'].rolling(14).sum()
            vwap = pv / vol.replace(0, np.nan)
            df['VWAP_like'] = (df['Close'] - vwap) / vwap

        logger.info("Engineering features created")

        return df

    def get_final_feature_list(self) -> List[str]:
        """
        Get final comprehensive feature list

        Returns:
            List of all features
        """
        return [
            # Price features
            'Open', 'High', 'Low', 'Close', 'Volume',

            # Momentum features
            'returns', 'log_returns',

            # Moving averages
            'MA_7', 'MA_14', 'MA_21', 'MA_30', 'MA_50', 'MA_200',
            f'RSI_7', f'RSI_14', f'RSI_21', f'RSI_30', f'RSI_50',
            f'MA_ratio_7', f'MA_ratio_14', f'MA_ratio_21', f'MA_ratio_30', f'MA_ratio_50',

            # Volatility features
            'ROLLING_VOL_20', 'ROLLING_VOL_50', 'BOLLINGER_BAND', 'ATR',

            # Volume features
            'VOLUME_MA_20', 'VOLUME_MA_50', 'VOLUME_DIFF', 'VOLUME_RATIO',

            # Advanced indicators
            'MACD', 'MACD_signal', 'MACD_diff',
            'KST', 'KST_signal',

            # Oscillators
            'RSI', 'Williams_R', 'Stoch_K', 'Stoch_D',

            # Trend indicators
            'DMI_plus', 'DMI_minus', 'ADX',
            'Aroon_Up', 'Aroon_Down',

            # Volume oscillators
            'CMF', 'OBV', 'Force_Index',

            # Futures comparison
            'future_returns', 'continuous_target', 'target',

            # Market factors
            'BENCHMARK_Close', 'BENCHMARK_returns', 'BENCHMARK_log_returns',
            'MARKET_beta', 'CROSS_RETURN',

            # Macro factors
            'MACRO_NYSA_20_day_avg', 'MACRO_USD_INDEX_signal',

            # Sentiment features
            'Simple_Sentiment_Volatility', 'News_Sentiment_Score',
            'Analyst_Target_Pct_Bias', 'Analyst_Sentiment_Score',

            # Lagged features (example)
            f'Close_lag_1', f'Close_lag_2', f'Close_lag_3', f'Close_lag_4', f'Close_lag_5',
            f'Volume_lag_1', f'Volume_lag_2', f'Volume_lag_3', f'Volume_lag_4', f'Volume_lag_5',

            # Rolling statistics
            'returns_roll_mean_3', 'returns_roll_std_3', 'returns_roll_mean_7', 'returns_roll_std_7',
            'Volume_roll_mean_3', 'Volume_roll_std_3', 'Volume_roll_mean_7', 'Volume_roll_std_7',

            # Advanced engineering features
            'Trend_Strength', 'Momentum_Scan', 'Vol_regime', 'Oscillator_Spread',
            'Volume_Weighted_RSI', 'BB_Position', 'KST_Confirmation', 'Aroon_Crossover',
            'DMI_Confidence', 'Flow_Trend', 'Combo_Momentum', 'HL_Compression'
        ]

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy: str = 'forward_fill',
        fill_value: float = None
    ) -> pd.DataFrame:
        """
        Handle missing values in the dataset

        Args:
            df: DataFrame
            strategy: 'forward_fill', 'backward_fill', 'mean', 'median', or custom function

        Returns:
            DataFrame with no missing values
        """
        logger.info(f"Handling missing values with strategy: {strategy}")

        original_size = len(df)
        df = df.copy()

        missing_before = df.isnull().sum().sum()

        if callable(strategy):
            df = df.apply(strategy)
        else:
            # Causal imputation only. Backward filling would copy future
            # values into the past, so every named strategy resolves to a
            # per-symbol forward fill (expanding statistics for mean/median).
            if strategy == 'backward_fill':
                logger.warning("Backward fill is leaky for time series; using forward fill instead.")
                strategy = 'forward_fill'

            def _causal_fill(group: pd.DataFrame) -> pd.DataFrame:
                # Never impute label columns: a filled NaN target is a
                # fabricated label, not missing-feature handling.
                label_cols = [
                    c for c in ('target', 'future_returns', 'continuous_target')
                    if c in group.columns
                ]
                saved_labels = group[label_cols].copy()
                if strategy in ('mean', 'median'):
                    numeric_cols = [
                        c for c in group.select_dtypes(include=[np.number]).columns
                        if c not in label_cols
                    ]
                    group = group.copy()
                    stat = 'mean' if strategy == 'mean' else 'median'
                    group[numeric_cols] = group[numeric_cols].fillna(
                        getattr(group[numeric_cols].expanding(min_periods=1), stat)()
                    )
                filled = group.ffill()
                if label_cols:
                    filled[label_cols] = saved_labels
                return filled

            if 'symbol' in df.columns:
                df = df.groupby('symbol', group_keys=False).apply(_causal_fill)
            else:
                df = _causal_fill(df)

        if fill_value is not None:
            df = df.fillna(fill_value)

        missing_after = df.isnull().sum().sum()
        removed_count = original_size * missing_before / (missing_before - missing_after)

        logger.info(f"Missing values handled: {missing_before} → {missing_after}")
        logger.info(f"Removed {removed_count:.0f} rows due to missing values")

        return df

    def clean_data(
        self,
        df: pd.DataFrame,
        symbol_col: str = 'symbol',
        date_col: str = 'date',
        min_data_points: int = 50
    ) -> pd.DataFrame:
        """
        Clean and validate the dataset

        Args:
            df: DataFrame
            symbol_col: Name of symbol column
            date_col: Name of date column
            min_data_points: Minimum data points required for processing

        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning dataset")

        df = df.copy()

        # Remove duplicate rows
        df = df.drop_duplicates()
        original_rows = len(df)
        df = df.drop_duplicates(subset=[symbol_col] + [date_col] if date_col else [symbol_col])
        duplicates_removed = original_rows - len(df)
        logger.info(f"Removed {duplicates_removed} duplicate rows")

        # Handle infinite values
        df = df.replace([np.inf, -np.inf], np.nan)

        # Remove symbols with insufficient data
        if symbol_col in df.columns:
            symbol_counts = df.groupby(symbol_col).size()
            valid_symbols = symbol_counts[symbol_counts >= min_data_points].index

            filtered_df = df[df[symbol_col].isin(valid_symbols)]
            excluded_symbols = symbol_counts[~symbol_counts.index.isin(valid_symbols)]
            logger.info(f"Removed {len(excluded_symbols)} symbols with insufficient data")

            df = filtered_df

        # Ensure date/index is sorted
        if date_col in df.columns:
            df = df.sort_values([symbol_col, date_col])
            df = df.drop_duplicates(subset=[symbol_col, date_col], keep='first')
        else:
            df = df.sort_index()

        logger.info(f"Cleaned dataset shape: {df.shape}")

        return df

    def run_correlation_analysis(
        self,
        df: pd.DataFrame,
        target_col: str = 'target',
        top_n: int = 30,
        output_dir: str = None
    ) -> pd.DataFrame:
        """
        Run correlation analysis between features and target.
        
        Args:
            df: DataFrame with features and target
            target_col: Target column name
            top_n: Number of top correlated features to return
            output_dir: Directory to save plots
            
        Returns:
            DataFrame with feature correlations to target
        """
        logger.info("Running correlation analysis...")
        
        # Select numeric features only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Exclude leakage/target columns
        exclude_cols = [target_col, 'continuous_target', 'future_returns', 'symbol_encoded', 
                       'date', 'BENCHMARK_Close', 'BENCHMARK_returns', 'BENCHMARK_log_returns']
        feature_cols = [c for c in numeric_cols if c not in exclude_cols and not c.startswith('BENCHMARK_')]
        
        # Calculate correlations with continuous target (more informative)
        if 'continuous_target' in df.columns:
            target_series = df['continuous_target']
        else:
            target_series = df[target_col].astype(float)
        
        correlations = []
        for col in feature_cols:
            try:
                # Pearson correlation
                corr = df[col].corr(target_series)
                # Spearman correlation (rank-based, captures non-linear)
                spearman = df[col].corr(target_series, method='spearman')
                correlations.append({
                    'feature': col,
                    'pearson_corr': corr,
                    'spearman_corr': spearman,
                    'abs_pearson': abs(corr),
                    'abs_spearman': abs(spearman)
                })
            except Exception:
                continue
        
        corr_df = pd.DataFrame(correlations).sort_values('abs_spearman', ascending=False)
        
        logger.info(f"Top {top_n} features by |Spearman| correlation with target:")
        for _, row in corr_df.head(top_n).iterrows():
            logger.info(f"  {row['feature']}: Pearson={row['pearson_corr']:.4f}, Spearman={row['spearman_corr']:.4f}")
        
        # Save correlation matrix heatmap for top features
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Top features correlation matrix
            top_features = corr_df.head(min(20, len(corr_df)))['feature'].tolist()
            if len(top_features) > 1:
                corr_matrix = df[top_features + [target_col]].corr()
                
                plt.figure(figsize=(14, 12))
                mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
                sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                           cmap='RdBu_r', center=0, square=True, 
                           cbar_kws={'label': 'Correlation'})
                plt.title(f'Feature Correlation Matrix (Top {len(top_features)} by Target Correlation)')
                plt.tight_layout()
                plt.savefig(output_path / 'correlation_matrix_top_features.png', dpi=150, bbox_inches='tight')
                plt.close()
                
                # Feature-target correlation bar plot
                plt.figure(figsize=(10, 8))
                top_n_plot = corr_df.head(top_n).iloc[::-1]  # Reverse for horizontal bar
                colors = ['red' if x < 0 else 'blue' for x in top_n_plot['spearman_corr']]
                plt.barh(top_n_plot['feature'], top_n_plot['spearman_corr'], color=colors, alpha=0.7)
                plt.xlabel('Spearman Correlation with Target')
                plt.title(f'Top {top_n} Features by Spearman Correlation with Target')
                plt.axvline(x=0, color='black', linewidth=0.5)
                plt.tight_layout()
                plt.savefig(output_path / 'feature_target_correlation.png', dpi=150, bbox_inches='tight')
                plt.close()
                
                # Save correlation CSV
                corr_df.to_csv(output_path / 'feature_target_correlations.csv', index=False)
                logger.info(f"Saved correlation analysis to {output_path}")
        
        return corr_df

    def run_eda_target_analysis(
        self,
        df: pd.DataFrame,
        target_col: str = 'target',
        output_dir: str = None
    ) -> dict:
        """
        Run exploratory data analysis on target variable.
        
        Args:
            df: DataFrame with target
            target_col: Target column name
            output_dir: Directory to save plots
            
        Returns:
            Dictionary with EDA results
        """
        logger.info("Running target EDA...")
        
        results = {}
        
        # Target distribution
        target_dist = df[target_col].value_counts().sort_index()
        target_pct = df[target_col].value_counts(normalize=True).sort_index()
        results['distribution'] = target_dist.to_dict()
        results['distribution_pct'] = target_pct.to_dict()
        
        logger.info(f"Target distribution:\n{target_pct}")
        
        # Continuous target stats
        if 'continuous_target' in df.columns:
            cont_target = df['continuous_target'].dropna()
            results['continuous_stats'] = {
                'mean': float(cont_target.mean()),
                'std': float(cont_target.std()),
                'skew': float(cont_target.skew()),
                'kurtosis': float(cont_target.kurtosis()),
                'min': float(cont_target.min()),
                'max': float(cont_target.max()),
                'q25': float(cont_target.quantile(0.25)),
                'q50': float(cont_target.quantile(0.50)),
                'q75': float(cont_target.quantile(0.75)),
            }
            logger.info(f"Continuous target stats: mean={cont_target.mean():.4f}, std={cont_target.std():.4f}, skew={cont_target.skew():.4f}")
        
        # Target by symbol
        if 'symbol' in df.columns:
            target_by_symbol = df.groupby('symbol')[target_col].value_counts(normalize=True).unstack(fill_value=0)
            results['by_symbol'] = target_by_symbol.to_dict()
            
            # Symbols with most "Up" predictions potential
            if 1 in target_by_symbol.columns:
                up_pct_by_symbol = target_by_symbol[1].sort_values(ascending=False)
                results['up_pct_by_symbol'] = up_pct_by_symbol.to_dict()
                logger.info(f"Top 10 symbols by 'Up' %: {up_pct_by_symbol.head(10).to_dict()}")
        
        # Target by month/year (seasonality)
        if 'date' in df.columns:
            df_temp = df.copy()
            df_temp['month'] = df_temp['date'].dt.month
            df_temp['year'] = df_temp['date'].dt.year
            
            target_by_month = df_temp.groupby('month')[target_col].value_counts(normalize=True).unstack(fill_value=0)
            results['by_month'] = target_by_month.to_dict()
            
            target_by_year = df_temp.groupby('year')[target_col].value_counts(normalize=True).unstack(fill_value=0)
            results['by_year'] = target_by_year.to_dict()
            
            logger.info(f"Target by month:\n{target_by_month}")
        
        # Return distribution by target class
        if 'future_returns' in df.columns:
            returns_by_class = {}
            for cls in sorted(df[target_col].unique()):
                cls_returns = df[df[target_col] == cls]['future_returns'].dropna()
                returns_by_class[int(cls)] = {
                    'mean': float(cls_returns.mean()),
                    'std': float(cls_returns.std()),
                    'count': int(len(cls_returns))
                }
            results['returns_by_class'] = returns_by_class
        
        # Save plots
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Target distribution pie/bar
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Bar plot
            target_pct.plot(kind='bar', ax=axes[0], color=['red', 'gray', 'green'])
            axes[0].set_title('Target Class Distribution')
            axes[0].set_xlabel('Class (-1=Down, 0=Hold, 1=Up)')
            axes[0].set_ylabel('Percentage')
            axes[0].tick_params(axis='x', rotation=0)
            
            # Pie chart
            axes[1].pie(target_pct.values, labels=['Down', 'Hold', 'Up'], 
                       autopct='%1.1f%%', colors=['red', 'gray', 'green'])
            axes[1].set_title('Target Class Distribution')
            
            plt.tight_layout()
            plt.savefig(output_path / 'target_distribution.png', dpi=150, bbox_inches='tight')
            plt.close()
            
            # Continuous target histogram
            if 'continuous_target' in df.columns:
                plt.figure(figsize=(10, 6))
                cont_target = df['continuous_target'].dropna()
                plt.hist(cont_target, bins=100, alpha=0.7, edgecolor='black')
                plt.axvline(cont_target.mean(), color='red', linestyle='--', label=f'Mean: {cont_target.mean():.4f}')
                plt.axvline(0, color='black', linestyle='-', linewidth=0.5)
                plt.xlabel('5-Day Forward Return')
                plt.ylabel('Frequency')
                plt.title('Distribution of Continuous Target (5-Day Forward Returns)')
                plt.legend()
                plt.tight_layout()
                plt.savefig(output_path / 'continuous_target_distribution.png', dpi=150, bbox_inches='tight')
                plt.close()
                
                # Q-Q plot for normality check
                from scipy import stats
                plt.figure(figsize=(8, 6))
                stats.probplot(cont_target, dist="norm", plot=plt)
                plt.title('Q-Q Plot: Continuous Target vs Normal Distribution')
                plt.tight_layout()
                plt.savefig(output_path / 'continuous_target_qqplot.png', dpi=150, bbox_inches='tight')
                plt.close()
            
            # Target by month (seasonality)
            if 'date' in df.columns and 'by_month' in results:
                df_temp = df.copy()
                df_temp['month'] = df_temp['date'].dt.month
                monthly_up = df_temp.groupby('month').apply(lambda x: (x[target_col] == 1).mean())
                
                plt.figure(figsize=(10, 6))
                monthly_up.plot(kind='bar', color='green', alpha=0.7)
                plt.axhline(y=1/3, color='red', linestyle='--', label='Random (33%)')
                plt.xlabel('Month')
                plt.ylabel('Probability of Up')
                plt.title('Seasonality: Probability of Up by Month')
                plt.legend()
                plt.tight_layout()
                plt.savefig(output_path / 'target_seasonality_by_month.png', dpi=150, bbox_inches='tight')
                plt.close()
            
            logger.info(f"Saved EDA plots to {output_path}")
        
        return results


def resample_vwap(high, low, close, volume, freq='1D'):
    """Calculate volume-weighted average price"""
    df = pd.DataFrame({
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })
    df.index.name = 'date'

    resampled = (
        df.resample(freq).apply(lambda x: (x['high'] + x['low'] + x['close'] * 2).sum() / (6 * x['volume'].sum()))
    )

    return resampled


if __name__ == "__main__":
    from config import (
        FORBIDDEN_FEATURE_COLS,
        FORBIDDEN_FEATURE_PREFIXES,
        RAW_DIR,
        PROCESSED_DIR,
    )

    processor = DataProcessor()

    raw_path = RAW_DIR / "stock_data.parquet"
    processed_dir = PROCESSED_DIR
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("Data Processing Pipeline")
    print("=" * 50)

    if not raw_path.exists():
        raise SystemExit(f"Raw data not found: {raw_path}. Run data_collector.py first.")

    df = pd.read_parquet(raw_path)
    print(f"Loaded raw data: {df.shape}")

    # Normalize date column name
    if 'Date' in df.columns:
        df = df.rename(columns={'Date': 'date'})
    if 'index' in df.columns and 'date' not in df.columns:
        df = df.rename(columns={'index': 'date'})

    df['date'] = pd.to_datetime(df['date'])

    # Sort by symbol and date, drop duplicate (symbol, date)
    df = df.sort_values(['symbol', 'date'])
    df = df.drop_duplicates(subset=['symbol', 'date'], keep='first')

    # Create target variable per symbol
    processed_frames = []
    for symbol, group in df.groupby('symbol'):
        group = group.copy().sort_values('date')
        group = processor.prepare_target_variable(group, target_horizon=5, upsample_threshold=0.02)
        processed_frames.append(group)

    df = pd.concat(processed_frames, ignore_index=True)

    # Causal forward fill of FEATURE columns only, within symbol. Label
    # columns are never imputed: forward-filling a NaN tail target would
    # fabricate a label for rows whose horizon has not happened yet.
    _label_cols = {'target', 'future_returns', 'continuous_target'}

    def _ffill_features(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        feature_cols_all = [c for c in frame.columns if c not in _label_cols]
        frame[feature_cols_all] = frame.groupby('symbol')[feature_cols_all].ffill()
        return frame

    df = _ffill_features(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    labeled_df = df.dropna(subset=['target', 'future_returns']).copy()
    print(f"Labeled rows for EDA/training: {len(labeled_df):,} of {len(df):,} "
          f"({len(df) - len(labeled_df):,} newest rows retained for scoring with NaN target)")

    # ===== EDA & CORRELATION ANALYSIS =====
    print("\nRunning EDA and Correlation Analysis...")
    eda_dir = processed_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    # Target EDA (labelled rows only)
    eda_results = processor.run_eda_target_analysis(labeled_df, target_col='target', output_dir=str(eda_dir))

    # Correlation analysis (labelled rows only)
    corr_df = processor.run_correlation_analysis(labeled_df, target_col='target', top_n=30, output_dir=str(eda_dir))
    
    # Save EDA results
    import json
    with open(eda_dir / 'eda_results.json', 'w') as f:
        json.dump(eda_results, f, indent=2, default=str)
    print(f"Saved EDA results to {eda_dir}")

    # ===== FEATURE ENGINEERING =====
    print("\nEngineering features...")
    
    # Select numeric features for lag/rolling using the shared feature
    # contract (target/future/benchmark columns are never features).
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [
        c for c in numeric_cols
        if c not in FORBIDDEN_FEATURE_COLS
        and not c.startswith(FORBIDDEN_FEATURE_PREFIXES)
    ]
    print(f"Base features for engineering: {len(feature_cols)}")
    
    # Lag features (5 lags)
    df = processor.create_lag_features(df, feature_cols=['Close', 'Volume', 'returns', 'RSI', 'MACD'], max_lag=5)
    
    # Rolling features
    df = processor.create_rolling_features(df, feature_cols=['returns', 'Volume', 'RSI', 'MACD', 'ADX', 'BB_width'])
    
    # Scaling features (causal z-score, min-max position, extremes)
    scale_cols = [c for c in ['returns', 'Volume', 'RSI', 'MACD', 'ADX', 'BB_width',
                              'ATR', 'ROLLING_VOL_20', 'VOLUME_RATIO'] if c in df.columns]
    df = processor.add_scaling_features(df, numeric_cols=scale_cols)
    
    # Engineered combinations
    df = processor.create_engineering_features(df)
    
    print(f"Shape after feature engineering: {df.shape}")

    # Final cleaning: causal forward fill per symbol over features only.
    # Unlabelled newest rows are kept for scoring; the trainer drops them.
    df = _ffill_features(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    print(f"Final processed shape: {df.shape} "
          f"(labeled={int(df['target'].notna().sum()):,}, unlabeled newest={int(df['target'].isna().sum()):,})")

    # Save processed dataset
    output_path = processed_dir / "processed_data.parquet"
    df.to_parquet(output_path)
    print(f"Saved processed data: {output_path}")
    print(f"Processed shape: {df.shape}")
    print(f"Target distribution:\n{df['target'].value_counts(normalize=True)}")
