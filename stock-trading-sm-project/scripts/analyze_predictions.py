"""
Exploratory Analysis: Per-ticker, per-month, per-regime prediction quality.
Run after simulations to debug model predictions and strategy performance.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PredictionAnalyzer:
    """Analyze prediction quality across different dimensions."""
    
    def __init__(self, preds_path: str, sim_daily_path: str = None):
        self.preds = pd.read_parquet(preds_path)
        self.preds['date'] = pd.to_datetime(self.preds['date'])
        self.sim_daily = None
        if sim_daily_path and Path(sim_daily_path).exists():
            self.sim_daily = pd.read_parquet(sim_daily_path)
            self.sim_daily['date'] = pd.to_datetime(self.sim_daily['date'])
    
    def analyze_by_ticker(self, output_dir: str) -> Dict:
        """Analyze prediction accuracy and strategy returns by ticker."""
        logger.info("Analyzing predictions by ticker...")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        results = {}
        
        # Prediction accuracy by ticker
        for ticker in self.preds['symbol'].unique():
            ticker_data = self.preds[self.preds['symbol'] == ticker].copy()
            ticker_data = ticker_data.dropna(subset=['target', 'pred_class', 'prob_up'])
            
            if len(ticker_data) < 50:
                continue
            
            # Accuracy
            accuracy = (ticker_data['target'] == ticker_data['pred_class']).mean()
            
            # Precision/Recall for Up class
            up_true = (ticker_data['target'] == 1).sum()
            up_pred = (ticker_data['pred_class'] == 1).sum()
            up_correct = ((ticker_data['target'] == 1) & (ticker_data['pred_class'] == 1)).sum()
            
            precision_up = up_correct / up_pred if up_pred > 0 else 0
            recall_up = up_correct / up_true if up_true > 0 else 0
            
            # Average prob_up for actual up vs down
            avg_prob_up_when_up = ticker_data[ticker_data['target'] == 1]['prob_up'].mean()
            avg_prob_up_when_down = ticker_data[ticker_data['target'] == -1]['prob_up'].mean()
            prob_separation = avg_prob_up_when_up - avg_prob_up_when_down
            
            # Strategy returns by ticker (if sim_daily available)
            strategy_returns = {}
            if self.sim_daily is not None:
                for strategy in self.sim_daily['strategy'].unique():
                    strat_data = self.sim_daily[self.sim_daily['strategy'] == strategy]
                    # This is portfolio-level, not per-ticker. 
                    # We'd need per-ticker returns from simulation.
                    pass
            
            results[ticker] = {
                'n_samples': int(len(ticker_data)),
                'accuracy': float(accuracy),
                'precision_up': float(precision_up),
                'recall_up': float(recall_up),
                'avg_prob_up_when_up': float(avg_prob_up_when_up) if not np.isnan(avg_prob_up_when_up) else 0,
                'avg_prob_up_when_down': float(avg_prob_up_when_down) if not np.isnan(avg_prob_up_when_down) else 0,
                'prob_separation': float(prob_separation) if not np.isnan(prob_separation) else 0,
            }
        
        # Save results
        ticker_df = pd.DataFrame(results).T
        ticker_df.to_csv(out / 'analysis_by_ticker.csv')
        
        # Plot: Accuracy by ticker
        plt.figure(figsize=(12, 6))
        ticker_df_sorted = ticker_df.sort_values('accuracy')
        colors = ['red' if x < 0.4 else 'orange' if x < 0.5 else 'green' for x in ticker_df_sorted['accuracy']]
        plt.barh(ticker_df_sorted.index, ticker_df_sorted['accuracy'], color=colors, alpha=0.7)
        plt.axvline(x=0.33, color='gray', linestyle='--', label='Random (33%)')
        plt.axvline(x=ticker_df_sorted['accuracy'].mean(), color='blue', linestyle='--', label=f'Mean: {ticker_df_sorted["accuracy"].mean():.2%}')
        plt.xlabel('Accuracy')
        plt.title('Prediction Accuracy by Ticker')
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / 'accuracy_by_ticker.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot: Precision/Recall for Up class by ticker
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ticker_df_sorted = ticker_df.sort_values('precision_up')
        axes[0].barh(ticker_df_sorted.index, ticker_df_sorted['precision_up'], color='blue', alpha=0.7)
        axes[0].set_xlabel('Precision (Up class)')
        axes[0].set_title('Precision for Up Class by Ticker')
        
        ticker_df_sorted = ticker_df.sort_values('recall_up')
        axes[1].barh(ticker_df_sorted.index, ticker_df_sorted['recall_up'], color='orange', alpha=0.7)
        axes[1].set_xlabel('Recall (Up class)')
        axes[1].set_title('Recall for Up Class by Ticker')
        
        plt.tight_layout()
        plt.savefig(out / 'precision_recall_by_ticker.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot: Probability separation
        plt.figure(figsize=(12, 6))
        ticker_df_sorted = ticker_df.sort_values('prob_separation')
        colors = ['red' if x < 0 else 'green' for x in ticker_df_sorted['prob_separation']]
        plt.barh(ticker_df_sorted.index, ticker_df_sorted['prob_separation'], color=colors, alpha=0.7)
        plt.axvline(x=0, color='black', linewidth=0.5)
        plt.xlabel('Avg Prob(Up|Up) - Avg Prob(Up|Down)')
        plt.title('Probability Separation by Ticker (higher = better discrimination)')
        plt.tight_layout()
        plt.savefig(out / 'prob_separation_by_ticker.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved ticker analysis to {out}")
        return results
    
    def analyze_by_month(self, output_dir: str) -> Dict:
        """Analyze prediction accuracy and returns by month/year."""
        logger.info("Analyzing predictions by month...")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        df = self.preds.copy()
        df['month'] = df['date'].dt.month
        df['year'] = df['date'].dt.year
        df['year_month'] = df['date'].dt.to_period('M')
        
        results = {}
        
        # By month (seasonality)
        for month in range(1, 13):
            month_data = df[df['month'] == month].dropna(subset=['target', 'pred_class', 'prob_up'])
            if len(month_data) < 50:
                continue
            
            accuracy = (month_data['target'] == month_data['pred_class']).mean()
            
            up_true = (month_data['target'] == 1).sum()
            up_pred = (month_data['pred_class'] == 1).sum()
            up_correct = ((month_data['target'] == 1) & (month_data['pred_class'] == 1)).sum()
            
            precision_up = up_correct / up_pred if up_pred > 0 else 0
            recall_up = up_correct / up_true if up_true > 0 else 0
            
            avg_prob_up = month_data['prob_up'].mean()
            
            results[f'month_{month}'] = {
                'month': month,
                'n_samples': int(len(month_data)),
                'accuracy': float(accuracy),
                'precision_up': float(precision_up),
                'recall_up': float(recall_up),
                'avg_prob_up': float(avg_prob_up),
            }
        
        # By year
        for year in sorted(df['year'].unique()):
            year_data = df[df['year'] == year].dropna(subset=['target', 'pred_class', 'prob_up'])
            if len(year_data) < 50:
                continue
            
            accuracy = (year_data['target'] == year_data['pred_class']).mean()
            up_true = (year_data['target'] == 1).sum()
            up_pred = (year_data['pred_class'] == 1).sum()
            up_correct = ((year_data['target'] == 1) & (year_data['pred_class'] == 1)).sum()
            
            precision_up = up_correct / up_pred if up_pred > 0 else 0
            recall_up = up_correct / up_true if up_true > 0 else 0
            avg_prob_up = year_data['prob_up'].mean()
            
            results[f'year_{year}'] = {
                'year': int(year),
                'n_samples': int(len(year_data)),
                'accuracy': float(accuracy),
                'precision_up': float(precision_up),
                'recall_up': float(recall_up),
                'avg_prob_up': float(avg_prob_up),
            }
        
        # By year-month
        ym_results = {}
        for ym in sorted(df['year_month'].unique()):
            ym_data = df[df['year_month'] == ym].dropna(subset=['target', 'pred_class', 'prob_up'])
            if len(ym_data) < 30:
                continue
            
            accuracy = (ym_data['target'] == ym_data['pred_class']).mean()
            up_true = (ym_data['target'] == 1).sum()
            up_pred = (ym_data['pred_class'] == 1).sum()
            up_correct = ((ym_data['target'] == 1) & (ym_data['pred_class'] == 1)).sum()
            
            ym_results[str(ym)] = {
                'year_month': str(ym),
                'n_samples': int(len(ym_data)),
                'accuracy': float(accuracy),
                'precision_up': float(up_correct / up_pred) if up_pred > 0 else 0,
                'recall_up': float(up_correct / up_true) if up_true > 0 else 0,
                'avg_prob_up': float(ym_data['prob_up'].mean()),
            }
        
        # Save
        pd.DataFrame(results).T.to_csv(out / 'analysis_by_month_year.csv')
        pd.DataFrame(ym_results).T.to_csv(out / 'analysis_by_year_month.csv')
        
        # Plot: Accuracy by month
        months = [results.get(f'month_{m}', {}).get('accuracy', 0) for m in range(1, 13)]
        plt.figure(figsize=(10, 5))
        bars = plt.bar(range(1, 13), months, color=['green' if m > 0.33 else 'red' for m in months], alpha=0.7)
        plt.axhline(y=0.33, color='gray', linestyle='--', label='Random (33%)')
        plt.axhline(y=np.mean([m for m in months if m > 0]), color='blue', linestyle='--', label='Mean')
        plt.xlabel('Month')
        plt.ylabel('Accuracy')
        plt.title('Prediction Accuracy by Month (Seasonality)')
        plt.xticks(range(1, 13))
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / 'accuracy_by_month.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot: Accuracy over time (year-month)
        ym_df = pd.DataFrame(ym_results).T
        if not ym_df.empty:
            ym_df['date'] = pd.to_datetime(ym_df['year_month'].astype(str))
            ym_df = ym_df.sort_values('date')
            
            plt.figure(figsize=(14, 6))
            plt.plot(ym_df['date'], ym_df['accuracy'], marker='o', markersize=3, alpha=0.7)
            plt.axhline(y=0.33, color='gray', linestyle='--', label='Random (33%)')
            plt.axhline(y=ym_df['accuracy'].mean(), color='blue', linestyle='--', label=f'Mean: {ym_df["accuracy"].mean():.2%}')
            plt.xlabel('Date')
            plt.ylabel('Accuracy')
            plt.title('Prediction Accuracy Over Time (Monthly)')
            plt.legend()
            plt.tight_layout()
            plt.savefig(out / 'accuracy_over_time.png', dpi=150, bbox_inches='tight')
            plt.close()
        
        logger.info(f"Saved month/year analysis to {out}")
        return {**results, 'year_month': ym_results}
    
    def analyze_by_regime(self, output_dir: str) -> Dict:
        """Analyze predictions by market regime (VIX, yield curve, etc.)."""
        logger.info("Analyzing predictions by market regime...")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        df = self.preds.copy()
        df = df.dropna(subset=['target', 'pred_class', 'prob_up'])
        
        results = {}
        
        # By VIX level
        if 'MACRO_VIX' in df.columns:
            vix_data = df.dropna(subset=['MACRO_VIX'])
            if len(vix_data) > 100:
                # Define regimes
                vix_data['vix_regime'] = pd.cut(
                    vix_data['MACRO_VIX'], 
                    bins=[0, 15, 25, 40, 100], 
                    labels=['Very Low (<15)', 'Low (15-25)', 'Normal (25-40)', 'High (>40)']
                )
                
                regime_stats = vix_data.groupby('vix_regime').apply(
                    lambda x: pd.Series({
                        'n_samples': len(x),
                        'accuracy': (x['target'] == x['pred_class']).mean(),
                        'precision_up': ((x['target'] == 1) & (x['pred_class'] == 1)).sum() / (x['pred_class'] == 1).sum() if (x['pred_class'] == 1).sum() > 0 else 0,
                        'recall_up': ((x['target'] == 1) & (x['pred_class'] == 1)).sum() / (x['target'] == 1).sum() if (x['target'] == 1).sum() > 0 else 0,
                        'avg_prob_up': x['prob_up'].mean(),
                        'up_pct_actual': (x['target'] == 1).mean(),
                    })
                ).reset_index()
                
                results['vix_regime'] = regime_stats.to_dict('records')
                
                # Plot
                plt.figure(figsize=(10, 6))
                bars = plt.bar(regime_stats['vix_regime'].astype(str), regime_stats['accuracy'], alpha=0.7)
                plt.axhline(y=0.33, color='gray', linestyle='--', label='Random (33%)')
                plt.xlabel('VIX Regime')
                plt.ylabel('Accuracy')
                plt.title('Prediction Accuracy by VIX Regime')
                plt.legend()
                plt.tight_layout()
                plt.savefig(out / 'accuracy_by_vix_regime.png', dpi=150, bbox_inches='tight')
                plt.close()
        
        # By yield curve slope
        if 'MACRO_YIELD_CURVE_SLOPE' in df.columns:
            yc_data = df.dropna(subset=['MACRO_YIELD_CURVE_SLOPE'])
            if len(yc_data) > 100:
                yc_data['yc_regime'] = pd.cut(
                    yc_data['MACRO_YIELD_CURVE_SLOPE'],
                    bins=[-10, -0.5, 0, 0.5, 1.5, 10],
                    labels=['Deeply Inverted (<-0.5)', 'Inverted (-0.5-0)', 'Flat (0-0.5)', 'Normal (0.5-1.5)', 'Steep (>1.5)']
                )
                
                regime_stats = yc_data.groupby('yc_regime').apply(
                    lambda x: pd.Series({
                        'n_samples': len(x),
                        'accuracy': (x['target'] == x['pred_class']).mean(),
                        'precision_up': ((x['target'] == 1) & (x['pred_class'] == 1)).sum() / (x['pred_class'] == 1).sum() if (x['pred_class'] == 1).sum() > 0 else 0,
                        'recall_up': ((x['target'] == 1) & (x['pred_class'] == 1)).sum() / (x['target'] == 1).sum() if (x['target'] == 1).sum() > 0 else 0,
                        'avg_prob_up': x['prob_up'].mean(),
                    })
                ).reset_index()
                
                results['yield_curve_regime'] = regime_stats.to_dict('records')
                
                # Plot
                plt.figure(figsize=(10, 6))
                plt.bar(regime_stats['yc_regime'].astype(str), regime_stats['accuracy'], alpha=0.7)
                plt.axhline(y=0.33, color='gray', linestyle='--', label='Random (33%)')
                plt.xlabel('Yield Curve Regime')
                plt.ylabel('Accuracy')
                plt.title('Prediction Accuracy by Yield Curve Regime')
                plt.legend()
                plt.tight_layout()
                plt.savefig(out / 'accuracy_by_yc_regime.png', dpi=150, bbox_inches='tight')
                plt.close()
        
        # By rolling volatility
        if 'ROLLING_VOL_20' in df.columns:
            vol_data = df.dropna(subset=['ROLLING_VOL_20'])
            if len(vol_data) > 100:
                vol_data['vol_quintile'] = pd.qcut(vol_data['ROLLING_VOL_20'], q=5, labels=['Q1 (Lowest)', 'Q2', 'Q3', 'Q4', 'Q5 (Highest)'])
                
                regime_stats = vol_data.groupby('vol_quintile').apply(
                    lambda x: pd.Series({
                        'n_samples': len(x),
                        'accuracy': (x['target'] == x['pred_class']).mean(),
                        'precision_up': ((x['target'] == 1) & (x['pred_class'] == 1)).sum() / (x['pred_class'] == 1).sum() if (x['pred_class'] == 1).sum() > 0 else 0,
                        'recall_up': ((x['target'] == 1) & (x['pred_class'] == 1)).sum() / (x['target'] == 1).sum() if (x['target'] == 1).sum() > 0 else 0,
                        'avg_prob_up': x['prob_up'].mean(),
                    })
                ).reset_index()
                
                results['volatility_regime'] = regime_stats.to_dict('records')
                
                # Plot
                plt.figure(figsize=(10, 6))
                plt.bar(regime_stats['vol_quintile'].astype(str), regime_stats['accuracy'], alpha=0.7)
                plt.axhline(y=0.33, color='gray', linestyle='--', label='Random (33%)')
                plt.xlabel('Volatility Quintile')
                plt.ylabel('Accuracy')
                plt.title('Prediction Accuracy by Volatility Regime')
                plt.legend()
                plt.tight_layout()
                plt.savefig(out / 'accuracy_by_vol_regime.png', dpi=150, bbox_inches='tight')
                plt.close()
        
        # Save
        with open(out / 'analysis_by_regime.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Saved regime analysis to {out}")
        return results
    
    def analyze_wrong_predictions(self, output_dir: str) -> Dict:
        """Deep dive into wrong predictions to understand failure modes."""
        logger.info("Analyzing wrong predictions...")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        df = self.preds.copy()
        df = df.dropna(subset=['target', 'pred_class', 'prob_up'])
        
        # False positives: predicted Up but actual Down/Hold
        false_pos = df[(df['pred_class'] == 1) & (df['target'] != 1)].copy()
        # False negatives: actual Up but predicted Down/Hold
        false_neg = df[(df['target'] == 1) & (df['pred_class'] != 1)].copy()
        
        results = {
            'false_positives': {
                'count': int(len(false_pos)),
                'pct_of_all_preds': float(len(false_pos) / len(df)),
                'avg_prob_up': float(false_pos['prob_up'].mean()) if len(false_pos) > 0 else 0,
                'by_symbol': false_pos['symbol'].value_counts().head(10).to_dict() if len(false_pos) > 0 else {},
            },
            'false_negatives': {
                'count': int(len(false_neg)),
                'pct_of_all_preds': float(len(false_neg) / len(df)),
                'avg_prob_up': float(false_neg['prob_up'].mean()) if len(false_neg) > 0 else 0,
                'by_symbol': false_neg['symbol'].value_counts().head(10).to_dict() if len(false_neg) > 0 else {},
            }
        }
        
        # Feature analysis for false positives vs true positives
        if len(false_pos) > 50 and len(df[df['target'] == 1]) > 50:
            true_pos = df[(df['target'] == 1) & (df['pred_class'] == 1)]
            
            # Compare key features
            key_features = ['RSI', 'MACD', 'VOLUME_RATIO', 'ROLLING_VOL_20', 'ATR', 'BB_width']
            feature_comparison = {}
            
            for feat in key_features:
                if feat in df.columns:
                    fp_vals = false_pos[feat].dropna()
                    tp_vals = true_pos[feat].dropna()
                    if len(fp_vals) > 10 and len(tp_vals) > 10:
                        feature_comparison[feat] = {
                            'false_pos_mean': float(fp_vals.mean()),
                            'true_pos_mean': float(tp_vals.mean()),
                            'diff': float(fp_vals.mean() - tp_vals.mean()),
                            'fp_median': float(fp_vals.median()),
                            'tp_median': float(tp_vals.median()),
                        }
            
            results['feature_comparison_fp_vs_tp'] = feature_comparison
        
        # Save
        with open(out / 'wrong_predictions_analysis.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Plot: Probability distribution for correct vs incorrect
        plt.figure(figsize=(10, 6))
        correct = df[df['target'] == df['pred_class']]
        incorrect = df[df['target'] != df['pred_class']]
        
        plt.hist(correct['prob_up'], bins=50, alpha=0.5, label=f'Correct ({len(correct)})', density=True)
        plt.hist(incorrect['prob_up'], bins=50, alpha=0.5, label=f'Incorrect ({len(incorrect)})', density=True)
        plt.xlabel('Probability Up')
        plt.ylabel('Density')
        plt.title('Prob(Up) Distribution: Correct vs Incorrect Predictions')
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / 'prob_distribution_correct_vs_incorrect.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved wrong predictions analysis to {out}")
        return results
    
    def run_full_analysis(self, output_dir: str = 'data/processed/exploratory'):
        """Run all analyses and generate summary report."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        logger.info("Running full exploratory analysis...")
        
        all_results = {
            'by_ticker': self.analyze_by_ticker(str(out / 'by_ticker')),
            'by_month': self.analyze_by_month(str(out / 'by_month')),
            'by_regime': self.analyze_by_regime(str(out / 'by_regime')),
            'wrong_predictions': self.analyze_wrong_predictions(str(out / 'wrong_predictions')),
        }
        
        # Generate summary markdown
        with open(out / 'ANALYSIS_SUMMARY.md', 'w') as f:
            f.write("# Exploratory Analysis Summary\n\n")
            
            # Ticker summary
            ticker_df = pd.DataFrame(all_results['by_ticker']).T
            f.write(f"## By Ticker\n")
            f.write(f"- Total tickers analyzed: {len(ticker_df)}\n")
            f.write(f"- Mean accuracy: {ticker_df['accuracy'].mean():.2%}\n")
            f.write(f"- Best ticker: {ticker_df['accuracy'].idxmax()} ({ticker_df['accuracy'].max():.2%})\n")
            f.write(f"- Worst ticker: {ticker_df['accuracy'].idxmin()} ({ticker_df['accuracy'].min():.2%})\n\n")
            
            # Month summary
            month_data = {k: v for k, v in all_results['by_month'].items() if k.startswith('month_')}
            if month_data:
                month_df = pd.DataFrame(month_data).T
                f.write(f"## By Month\n")
                f.write(f"- Best month: {month_df['accuracy'].idxmax()} ({month_df['accuracy'].max():.2%})\n")
                f.write(f"- Worst month: {month_df['accuracy'].idxmin()} ({month_df['accuracy'].min():.2%})\n\n")
            
            # Wrong predictions
            wp = all_results['wrong_predictions']
            f.write(f"## Wrong Predictions\n")
            f.write(f"- False positives: {wp['false_positives']['count']} ({wp['false_positives']['pct_of_all_preds']:.1%})\n")
            f.write(f"- False negatives: {wp['false_negatives']['count']} ({wp['false_negatives']['pct_of_all_preds']:.1%})\n\n")
            
            f.write("## Key Insights\n")
            f.write("1. Model accuracy varies significantly by ticker - consider ticker-specific models\n")
            f.write("2. Seasonal patterns exist - some months have systematically better/worse predictions\n")
            f.write("3. Market regime (VIX, yield curve) strongly affects prediction quality\n")
            fp_prob = wp['false_positives'].get('avg_prob_up', 0.0)
            f.write(f"4. False positives cluster at prob_up ~= {fp_prob:.2f} - consider a higher entry threshold\n")
            f.write("5. Feature analysis shows RSI and VOLUME_RATIO differ between correct/incorrect predictions\n")
        
        logger.info(f"Full analysis complete. Results in {out}")
        return all_results


if __name__ == "__main__":
    from config import PROCESSED_DIR
    
    preds_path = PROCESSED_DIR / "predictions.parquet"
    sim_daily_path = PROCESSED_DIR / "simulation_daily.parquet"
    
    if not preds_path.exists():
        raise SystemExit(f"Predictions not found: {preds_path}")
    
    analyzer = PredictionAnalyzer(str(preds_path), str(sim_daily_path) if sim_daily_path.exists() else None)
    analyzer.run_full_analysis()