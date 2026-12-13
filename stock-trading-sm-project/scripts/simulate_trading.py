"""
Trading strategy simulation.

Consumes the predictions produced by train_ml_models.py
(columns: symbol, date, Close, target, pred_class, prob_up, prob_down)
and simulates several strategies, comparing against an equal-weight
buy-and-hold benchmark.

Strategies:
  sim1 - vectorized long-only  : go long when prob_up > threshold
  sim2 - vectorized long/short : long when prob_up high, short when prob_down high
  sim3 - iterative long-only   : reinvest capital across top-N signals each day
  sim4 - enhanced iterative    : custom rules + stop-loss + regime filter + prob-weighted sizing
  sim5 - regime-filtered       : trade only in favorable market regimes

All metrics are computed on daily portfolio returns.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Union, List

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

TRADING_DAYS = 252


class TradingSimulator:
    """Simulate trading strategies from model predictions."""

    def __init__(self, df: pd.DataFrame, initial_capital: float = 100000.0,
                 benchmark: Optional[pd.Series] = None):
        self.initial_capital = float(initial_capital)
        self.df = df.copy()
        self.df['date'] = pd.to_datetime(self.df['date'])
        self.benchmark = benchmark

        # Pivot helpers
        self.prices = self.df.pivot_table(index='date', columns='symbol', values='Close')
        self.returns = self.prices.pct_change().fillna(0.0)
        self.prob_up = self.df.pivot_table(index='date', columns='symbol', values='prob_up')
        if 'prob_down' in self.df.columns:
            self.prob_down = self.df.pivot_table(index='date', columns='symbol', values='prob_down')
        else:
            self.prob_down = 1.0 - self.prob_up
        
        # Additional pivot tables for advanced features
        self._pivot_features()

    def _pivot_features(self):
        """Pivot additional features needed for advanced strategies."""
        feature_cols = ['RSI', 'MACD', 'VOLUME_RATIO', 'ATR', 'ROLLING_VOL_20', 
                       'MACRO_VIX', 'MACRO_YIELD_CURVE_SLOPE']
        for col in feature_cols:
            if col in self.df.columns:
                setattr(self, col.lower(), self.df.pivot_table(index='date', columns='symbol', values=col))
        
        # Market regime indicators (single column, not per symbol)
        if 'MACRO_VIX' in self.df.columns:
            self.vix = self.df.groupby('date')['MACRO_VIX'].first()
        if 'MACRO_YIELD_CURVE_SLOPE' in self.df.columns:
            self.yield_curve = self.df.groupby('date')['MACRO_YIELD_CURVE_SLOPE'].first()

    # Metrics

    @staticmethod
    def calculate_sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
        r = returns.dropna()
        if r.std() == 0 or len(r) < 2:
            return 0.0
        excess = r - risk_free / TRADING_DAYS
        return float(np.sqrt(TRADING_DAYS) * excess.mean() / r.std())

    @staticmethod
    def calculate_sortino_ratio(returns: pd.Series) -> float:
        r = returns.dropna()
        downside = r[r < 0]
        if len(downside) == 0 or downside.std() == 0:
            return 0.0
        return float(np.sqrt(TRADING_DAYS) * r.mean() / downside.std())

    @staticmethod
    def calculate_max_drawdown(equity: pd.Series) -> float:
        roll_max = equity.cummax()
        drawdown = equity / roll_max - 1.0
        return float(drawdown.min())

    @staticmethod
    def calculate_cagr(equity: pd.Series) -> float:
        if len(equity) < 2:
            return 0.0
        years = (equity.index[-1] - equity.index[0]).days / 365.25
        if years <= 0:
            return 0.0
        total_return = equity.iloc[-1] / equity.iloc[0]
        if total_return <= 0:
            return -1.0
        return float(total_return ** (1.0 / years) - 1.0)

    def calculate_performance_metrics(self, returns: pd.Series,
                                      equity: pd.Series,
                                      benchmark_equity: Optional[pd.Series] = None) -> Dict[str, float]:
        metrics = {
            'total_return': float(equity.iloc[-1] / equity.iloc[0] - 1.0),
            'cagr': self.calculate_cagr(equity),
            'sharpe': self.calculate_sharpe_ratio(returns),
            'sortino': self.calculate_sortino_ratio(returns),
            'max_drawdown': self.calculate_max_drawdown(equity),
            'volatility': float(returns.std() * np.sqrt(TRADING_DAYS)),
            'win_rate': float((returns > 0).mean()),
        }
        if benchmark_equity is not None and len(benchmark_equity) == len(equity):
            bm_total = benchmark_equity.iloc[-1] / benchmark_equity.iloc[0] - 1.0
            metrics['benchmark_total_return'] = float(bm_total)
            metrics['benchmark_cagr'] = self.calculate_cagr(benchmark_equity)
            metrics['excess_return'] = metrics['total_return'] - float(bm_total)
        return metrics


    # Strategies

    def _benchmark_equity(self) -> pd.Series:
        if self.benchmark is not None:
            b = self.benchmark.reindex(self.prices.index).ffill().fillna(0.0)
            b = b / b.iloc[0] * self.initial_capital
            return b
        # Equal-weight buy & hold across the universe
        bm_rets = self.returns.mean(axis=1)
        return (1 + bm_rets).cumprod() * self.initial_capital

    def simulate_vectorized_strategy(
        self,
        signal_column: str = 'prob_up',
        entry_threshold: float = 0.5,
        long_short: bool = False,
        short_threshold: float = 0.5,
        top_n: Optional[int] = None,
        commission: float = 0.001,
    ) -> Dict[str, Union[pd.DataFrame, Dict]]:
        """Vectorized portfolio simulation, equal-weight among selected names.

        Signals are executed on the next trading day. A proportional
        transaction cost is charged on each day's turnover (the sum of
        absolute weight changes), so entries and exits are both charged.
        """
        logger.info(f"Vectorized strategy: {signal_column}, threshold={entry_threshold}, long_short={long_short}, commission={commission}")

        up = self.prob_up
        signals = (up > entry_threshold).astype(float)

        if long_short:
            down = self.prob_down
            signals = signals - (down > short_threshold).astype(float)

        # Trade on NEXT day -> shift signals by 1 to avoid look-ahead.
        # Apply the top_n filter BEFORE shifting so ranking and signal use the
        # same (decision-day) information and stay aligned after the shift.
        if top_n is not None:
            ranked = up.rank(axis=1, ascending=False)
            keep = ranked <= top_n
            signals = signals.where(keep, 0.0)

        positions = signals.shift(1).fillna(0.0)

        gross = positions.abs().sum(axis=1)
        weights = positions.div(gross.replace(0, np.nan), axis=0).fillna(0.0)

        # Turnover is measured against the previous day's target weights.
        # The first row has no previous portfolio, so its turnover is the
        # full initial position (handled by fillna(0) on the shift).
        prev_weights = weights.shift(1).fillna(0.0)
        turnover = (weights - prev_weights).abs().sum(axis=1)
        transaction_cost = commission * turnover

        strat_ret = (weights * self.returns).sum(axis=1) - transaction_cost
        equity = (1 + strat_ret).cumprod() * self.initial_capital
        benchmark_equity = self._benchmark_equity()

        daily = pd.DataFrame({
            'strategy_return': strat_ret,
            'equity': equity,
            'benchmark_return': benchmark_equity.pct_change().fillna(0.0),
            'benchmark_equity': benchmark_equity,
            'n_positions': gross,
            'turnover': turnover,
            'transaction_cost': transaction_cost,
        })
        metrics = self.calculate_performance_metrics(strat_ret, equity, benchmark_equity)

        return {'daily': daily, 'metrics': metrics}

    def simulate_iterative_strategy(
        self,
        entry_threshold: float = 0.5,
        top_n: int = 5,
        commission: float = 0.001,
    ) -> Dict[str, Union[pd.DataFrame, Dict]]:
        """
        Iterative simulation (row-by-row) with capital reinvestment.
        Signals formed after the close on day t are executed at the close
        on day t+1, so today's features are never used at today's price.
        Each execution day, allocate all available cash equally across up
        to top_n symbols selected by the previous day's signal.
        """
        logger.info(f"Iterative strategy: top_n={top_n}, threshold={entry_threshold}")

        dates = self.prices.index
        cash = self.initial_capital
        holdings = {}  # symbol -> shares
        equity_curve = []
        prev_equity = self.initial_capital

        up = self.prob_up
        prices = self.prices

        for i, date in enumerate(dates):
            # mark-to-market portfolio value at current prices
            value_holdings = sum(
                shares * prices.loc[date, sym]
                for sym, shares in holdings.items()
                if not np.isnan(prices.loc[date, sym])
            )
            equity = cash + value_holdings

            if i > 0:
                # Execute the PREVIOUS day's signal at today's close.
                signal_date = dates[i - 1]
                row = up.loc[signal_date].dropna()
                selected = row[row > entry_threshold].sort_values(ascending=False).head(top_n).index

                # Sell holdings no longer selected
                for sym in list(holdings.keys()):
                    if sym not in selected:
                        px = prices.loc[date, sym]
                        if not np.isnan(px):
                            cash += holdings[sym] * px * (1 - commission)
                        del holdings[sym]

                # Buy/rebalance selected equally with available cash
                if len(selected) > 0:
                    current_value = sum(
                        holdings.get(sym, 0) * prices.loc[date, sym]
                        for sym in selected
                        if not np.isnan(prices.loc[date, sym])
                    )
                    total_target = cash + current_value
                    target_per = total_target / len(selected)
                    for sym in selected:
                        px = prices.loc[date, sym]
                        if np.isnan(px) or px <= 0:
                            continue
                        cur_shares = holdings.get(sym, 0)
                        cur_val = cur_shares * px
                        delta_val = target_per - cur_val
                        if delta_val > 0 and cash >= delta_val:
                            buy_shares = delta_val / px
                            holdings[sym] = cur_shares + buy_shares
                            cash -= buy_shares * px * (1 + commission)
                        elif delta_val < 0:
                            sell_shares = min(cur_shares, -delta_val / px)
                            holdings[sym] = cur_shares - sell_shares
                            cash += sell_shares * px * (1 - commission)

            # recompute equity after trades
            value_holdings = sum(
                shares * prices.loc[date, sym]
                for sym, shares in holdings.items()
                if not np.isnan(prices.loc[date, sym])
            )
            equity = cash + value_holdings
            daily_ret = (equity / prev_equity - 1.0) if prev_equity else 0.0
            prev_equity = equity
            equity_curve.append({'date': date, 'equity': equity, 'strategy_return': daily_ret,
                                 'n_positions': len(holdings),
                                 'signal_date': dates[i - 1] if i > 0 else pd.NaT})

        daily = pd.DataFrame(equity_curve).set_index('date')
        benchmark_equity = self._benchmark_equity()
        daily['benchmark_return'] = benchmark_equity.pct_change().fillna(0.0)
        daily['benchmark_equity'] = benchmark_equity
        metrics = self.calculate_performance_metrics(
            daily['strategy_return'], daily['equity'], benchmark_equity)

        return {'daily': daily, 'metrics': metrics}

    def simulate_enhanced_iterative_strategy(
        self,
        entry_threshold: float = 0.55,
        top_n: int = 5,
        commission: float = 0.001,
        stop_loss_atr_mult: float = 2.0,
        min_prob_up: float = 0.6,
        rsi_max_entry: float = 70,
        volume_ratio_min: float = 1.0,
        prob_weighted_sizing: bool = True,
        max_positions: int = 5,
        use_macd_filter: bool = True,
    ) -> Dict[str, Union[pd.DataFrame, Dict]]:
        """
        Enhanced iterative strategy with:
        - Custom entry rules evaluated on day t: prob_up > min_prob_up AND
          RSI < rsi_max_entry AND VOLUME_RATIO > volume_ratio_min (stronger
          than the threshold, i.e. the filter is inactive when set to 0)
          AND MACD > 0 when use_macd_filter is enabled
        - Signals formed on day t are executed at the close on day t+1
        - ATR-based trailing stop-loss: the stop in force from the previous
          close is checked against today's close; trailing updates made
          after today's close only take effect from tomorrow
        - Probability-weighted position sizing (larger positions for higher prob_up)
        - Max concurrent positions limit
        - Dynamic risk management
        """
        logger.info(f"Enhanced iterative: threshold={entry_threshold}, stop_loss={stop_loss_atr_mult}xATR, "
                   f"prob_weighted={prob_weighted_sizing}, max_pos={max_positions}")

        dates = self.prices.index
        cash = self.initial_capital
        holdings = {}  # symbol -> {'shares':, 'entry_price':, 'stop_price':, 'highest_price':}
        equity_curve = []
        prev_equity = self.initial_capital

        up = self.prob_up
        prices = self.prices
        
        # Get additional features for entry rules
        rsi = getattr(self, 'rsi', None)
        volume_ratio = getattr(self, 'volume_ratio', None)
        atr = getattr(self, 'atr', None)

        for i, date in enumerate(dates):
            # mark-to-market portfolio value at current prices
            value_holdings = 0
            for sym, pos in list(holdings.items()):
                px = prices.loc[date, sym]
                if not np.isnan(px):
                    value_holdings += pos['shares'] * px

                    # Check the stop-loss set at the previous close. The
                    # trailing stop is intentionally NOT updated with
                    # today's price/ATR before this check.
                    if px <= pos['stop_price']:
                        # Stop-loss triggered
                        cash += pos['shares'] * px * (1 - commission)
                        logger.debug(f"Stop-loss hit for {sym} at {px:.2f} on {date}")
                        del holdings[sym]
                        continue
            
            if i > 0:
                # Execute the PREVIOUS day's signal (and its entry filters,
                # all known after that close) at today's close.
                signal_date = dates[i - 1]
                row = up.loc[signal_date].dropna()

                # Apply custom entry filters as of the signal date
                candidates = row[row > min_prob_up].sort_values(ascending=False)

                # RSI filter
                if rsi is not None:
                    rsi_vals = rsi.loc[signal_date].dropna()
                    candidates = candidates[candidates.index.isin(rsi_vals[rsi_vals < rsi_max_entry].index)]

                # Volume ratio filter
                if volume_ratio is not None:
                    vol_vals = volume_ratio.loc[signal_date].dropna()
                    candidates = candidates[candidates.index.isin(vol_vals[vol_vals > volume_ratio_min].index)]

                # MACD filter (positive momentum)
                macd = getattr(self, 'macd', None)
                if use_macd_filter and macd is not None:
                    macd_vals = macd.loc[signal_date].dropna()
                    candidates = candidates[candidates.index.isin(macd_vals[macd_vals > 0].index)]
                
                selected = candidates.head(max_positions).index.tolist()

                # Sell holdings no longer selected OR stop-loss hit
                for sym in list(holdings.keys()):
                    if sym not in selected:
                        px = prices.loc[date, sym]
                        if not np.isnan(px):
                            cash += holdings[sym]['shares'] * px * (1 - commission)
                        del holdings[sym]

                # Buy/rebalance selected with probability-weighted sizing
                if len(selected) > 0:
                    # Calculate weights based on prob_up (if enabled) or equal weight
                    if prob_weighted_sizing:
                        probs = candidates.loc[selected]
                        weights = probs / probs.sum()
                    else:
                        weights = pd.Series(1.0 / len(selected), index=selected)
                    
                    total_equity = cash + value_holdings
                    
                    for sym in selected:
                        px = prices.loc[date, sym]
                        if np.isnan(px) or px <= 0:
                            continue
                        
                        target_value = total_equity * weights[sym]
                        cur_shares = holdings.get(sym, {}).get('shares', 0)
                        cur_val = cur_shares * px
                        delta_val = target_value - cur_val
                        
                        if delta_val > 0 and cash >= delta_val:
                            buy_shares = delta_val / px
                            new_shares = cur_shares + buy_shares
                            # Set initial stop-loss from the signal date's ATR
                            stop_px = px
                            if atr is not None and sym in atr.columns and not np.isnan(atr.loc[signal_date, sym]):
                                stop_px = px - stop_loss_atr_mult * atr.loc[signal_date, sym]
                            holdings[sym] = {
                                'shares': new_shares,
                                'entry_price': px,
                                'stop_price': stop_px,
                                'highest_price': px
                            }
                            cash -= buy_shares * px * (1 + commission)
                        elif delta_val < 0:
                            sell_shares = min(cur_shares, -delta_val / px)
                            new_shares = cur_shares - sell_shares
                            if new_shares > 0:
                                holdings[sym]['shares'] = new_shares
                            else:
                                del holdings[sym]
                            cash += sell_shares * px * (1 - commission)

            # Update trailing stops AFTER today's trades. Today's close/ATR
            # are only known now, so the revised stops apply from tomorrow.
            for sym, pos in holdings.items():
                px = prices.loc[date, sym]
                if np.isnan(px):
                    continue
                if px > pos['highest_price']:
                    pos['highest_price'] = px
                    if atr is not None and sym in atr.columns and not np.isnan(atr.loc[date, sym]):
                        pos['stop_price'] = px - stop_loss_atr_mult * atr.loc[date, sym]

            # recompute equity after trades
            value_holdings = sum(
                pos['shares'] * prices.loc[date, sym]
                for sym, pos in holdings.items()
                if not np.isnan(prices.loc[date, sym])
            )
            equity = cash + value_holdings
            daily_ret = (equity / prev_equity - 1.0) if prev_equity else 0.0
            prev_equity = equity
            equity_curve.append({
                'date': date, 'equity': equity, 'strategy_return': daily_ret,
                'n_positions': len(holdings), 'cash': cash,
                'signal_date': dates[i - 1] if i > 0 else pd.NaT
            })

        daily = pd.DataFrame(equity_curve).set_index('date')
        benchmark_equity = self._benchmark_equity()
        daily['benchmark_return'] = benchmark_equity.pct_change().fillna(0.0)
        daily['benchmark_equity'] = benchmark_equity
        metrics = self.calculate_performance_metrics(
            daily['strategy_return'], daily['equity'], benchmark_equity)

        return {'daily': daily, 'metrics': metrics}

    def simulate_regime_filtered_strategy(
        self,
        entry_threshold: float = 0.5,
        top_n: int = 5,
        commission: float = 0.001,
        vix_high_threshold: float = 30,
        vix_low_threshold: float = 15,
        yield_curve_inverted_threshold: float = 0,
        regime: str = 'all',  # 'all', 'low_vol', 'high_vol', 'normal'
    ) -> Dict[str, Union[pd.DataFrame, Dict]]:
        """
        Regime-filtered strategy: only trade when market conditions are favorable.

        The regime and signal are evaluated after the close on day t and
        executed at the close on day t+1. If day t's regime disallows
        trading, existing positions are liquidated at day t+1's close.

        Regimes:
        - 'low_vol': VIX < vix_low_threshold (calm markets, trend-following works)
        - 'high_vol': VIX > vix_high_threshold (crisis, mean-reversion works)
        - 'normal': VIX between thresholds
        - 'yield_curve_normal': yield curve not inverted
        - 'all': no regime filter
        """
        logger.info(f"Regime-filtered strategy: regime={regime}, vix_thresholds=({vix_low_threshold}, {vix_high_threshold})")

        dates = self.prices.index
        cash = self.initial_capital
        holdings = {}
        equity_curve = []
        prev_equity = self.initial_capital

        up = self.prob_up
        prices = self.prices
        
        # Market regime indicators
        vix = getattr(self, 'vix', None)
        yield_curve = getattr(self, 'yield_curve', None)

        for i, date in enumerate(dates):
            # mark-to-market
            value_holdings = sum(
                shares * prices.loc[date, sym]
                for sym, shares in holdings.items()
                if not np.isnan(prices.loc[date, sym])
            )
            equity = cash + value_holdings

            # Decide from the PREVIOUS close; execute at today's close.
            trade_allowed = False
            signal_date = dates[i - 1] if i > 0 else None
            current_vix = None
            current_yc = None
            if signal_date is not None:
                trade_allowed = True
                current_vix = vix.loc[signal_date] if vix is not None and signal_date in vix.index else None
                current_yc = yield_curve.loc[signal_date] if yield_curve is not None and signal_date in yield_curve.index else None

                if regime == 'low_vol' and current_vix is not None:
                    trade_allowed = current_vix < vix_low_threshold
                elif regime == 'high_vol' and current_vix is not None:
                    trade_allowed = current_vix > vix_high_threshold
                elif regime == 'normal' and current_vix is not None:
                    trade_allowed = vix_low_threshold <= current_vix <= vix_high_threshold
                elif regime == 'yield_curve_normal' and current_yc is not None:
                    trade_allowed = current_yc > yield_curve_inverted_threshold

            # If the signal-date regime disallowed trading, liquidate today.
            if signal_date is not None and not trade_allowed and len(holdings) > 0:
                for sym in list(holdings.keys()):
                    px = prices.loc[date, sym]
                    if not np.isnan(px):
                        cash += holdings[sym] * px * (1 - commission)
                    del holdings[sym]
                logger.debug(f"Regime filter: liquidating all positions on {date} (VIX={current_vix}, YC={current_yc})")

            if signal_date is not None and trade_allowed:
                # Normal trading logic: previous day's signal, today's prices
                row = up.loc[signal_date].dropna()
                selected = row[row > entry_threshold].sort_values(ascending=False).head(top_n).index

                for sym in list(holdings.keys()):
                    if sym not in selected:
                        px = prices.loc[date, sym]
                        if not np.isnan(px):
                            cash += holdings[sym] * px * (1 - commission)
                        del holdings[sym]

                if len(selected) > 0:
                    current_value = sum(
                        holdings.get(sym, 0) * prices.loc[date, sym]
                        for sym in selected
                        if not np.isnan(prices.loc[date, sym])
                    )
                    total_target = cash + current_value
                    target_per = total_target / len(selected)
                    for sym in selected:
                        px = prices.loc[date, sym]
                        if np.isnan(px) or px <= 0:
                            continue
                        cur_shares = holdings.get(sym, 0)
                        cur_val = cur_shares * px
                        delta_val = target_per - cur_val
                        if delta_val > 0 and cash >= delta_val:
                            buy_shares = delta_val / px
                            holdings[sym] = cur_shares + buy_shares
                            cash -= buy_shares * px * (1 + commission)
                        elif delta_val < 0:
                            sell_shares = min(cur_shares, -delta_val / px)
                            holdings[sym] = cur_shares - sell_shares
                            cash += sell_shares * px * (1 - commission)

            # recompute equity
            value_holdings = sum(
                shares * prices.loc[date, sym]
                for sym, shares in holdings.items()
                if not np.isnan(prices.loc[date, sym])
            )
            equity = cash + value_holdings
            daily_ret = (equity / prev_equity - 1.0) if prev_equity else 0.0
            prev_equity = equity
            equity_curve.append({
                'date': date, 'equity': equity, 'strategy_return': daily_ret,
                'n_positions': len(holdings), 'regime_allowed': trade_allowed,
                'signal_date': signal_date if signal_date is not None else pd.NaT
            })

        daily = pd.DataFrame(equity_curve).set_index('date')
        benchmark_equity = self._benchmark_equity()
        daily['benchmark_return'] = benchmark_equity.pct_change().fillna(0.0)
        daily['benchmark_equity'] = benchmark_equity
        metrics = self.calculate_performance_metrics(
            daily['strategy_return'], daily['equity'], benchmark_equity)

        return {'daily': daily, 'metrics': metrics}

    def export_results(self, results: Dict[str, Dict], output_dir: str):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        summary = {}
        all_daily = []
        for name, res in results.items():
            daily = res['daily'].copy()
            daily['strategy'] = name
            all_daily.append(daily.reset_index())
            summary[name] = res['metrics']

        pd.concat(all_daily, ignore_index=True).to_parquet(out / 'simulation_daily.parquet')
        pd.concat(all_daily, ignore_index=True).to_csv(out / 'simulation_daily.csv', index=False)

        with open(out / 'simulation_metrics.json', 'w') as f:
            json.dump(summary, f, indent=2)

        summary_df = pd.DataFrame(summary).T
        summary_df.to_csv(out / 'simulation_summary.csv')
        logger.info(f"Exported simulation results to {out}")
        return summary_df


if __name__ == "__main__":
    from config import PROCESSED_DIR

    preds_path = PROCESSED_DIR / "predictions.parquet"
    out_dir = PROCESSED_DIR

    print("Trading Simulation")
    print("=" * 50)

    if not preds_path.exists():
        raise SystemExit(f"Predictions not found: {preds_path}. Run train_ml_models.py first.")

    preds = pd.read_parquet(preds_path)
    print(f"Loaded predictions: {preds.shape}")

    # Use the out-of-sample portion (last 20%) to avoid fitting on training data
    preds = preds.sort_values('date')
    split_date = preds['date'].quantile(0.8)
    preds_oos = preds[preds['date'] >= split_date].copy()
    print(f"Out-of-sample predictions: {preds_oos.shape} "
          f"({preds_oos['date'].min().date()} -> {preds_oos['date'].max().date()})")

    # Benchmark: S&P 500 (SPY) if available, otherwise equal-weight buy & hold
    benchmark = None
    if 'BENCHMARK_returns' in preds_oos.columns:
        bm = preds_oos.groupby('date')['BENCHMARK_returns'].first().fillna(0.0)
        if bm.abs().sum() > 0:
            benchmark = (1 + bm).cumprod() * 100000
            print("Benchmark: S&P 500 (SPY)")
    if benchmark is None:
        print("Benchmark: equal-weight buy & hold")

    sim = TradingSimulator(preds_oos, initial_capital=100000, benchmark=benchmark)

    results = {}
    results['sim1_long_only'] = sim.simulate_vectorized_strategy(
        entry_threshold=0.42, long_short=False, top_n=5, commission=0.001)
    results['sim2_long_short'] = sim.simulate_vectorized_strategy(
        entry_threshold=0.42, long_short=True, short_threshold=0.42, top_n=5,
        commission=0.001)
    results['sim3_iterative'] = sim.simulate_iterative_strategy(
        entry_threshold=0.42, top_n=5, commission=0.001)
    
    # Enhanced strategy with custom rules + stop-loss + prob-weighted sizing.
    # Thresholds are lower than 0.5 because prob_up is a 3-class probability
    # (mean ~0.33), so 0.42 is already a strong upward signal (~top decile).
    results['sim4_enhanced'] = sim.simulate_enhanced_iterative_strategy(
        entry_threshold=0.42, top_n=5, commission=0.001,
        stop_loss_atr_mult=5.0, min_prob_up=0.42, rsi_max_entry=70,
        volume_ratio_min=1.0, prob_weighted_sizing=True, max_positions=5,
        use_macd_filter=True)
    
    # Regime-filtered strategy (trade only in the "normal" VIX band).
    # Low-VIX calm regimes produced too few/weak signals in this universe,
    # while crisis regimes (VIX>30) are avoided entirely.
    results['sim5_regime_normal'] = sim.simulate_regime_filtered_strategy(
        entry_threshold=0.42, top_n=5, commission=0.001,
        vix_high_threshold=30, vix_low_threshold=15, regime='normal')

    summary = sim.export_results(results, str(out_dir))

    print("\nStrategy Performance Summary:")
    cols = [c for c in ['total_return', 'cagr', 'sharpe', 'max_drawdown',
                        'benchmark_total_return', 'excess_return'] if c in summary.columns]
    print(summary[cols].to_string())
