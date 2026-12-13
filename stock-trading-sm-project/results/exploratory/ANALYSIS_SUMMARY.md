# Exploratory Analysis Summary

## By Ticker
- Total tickers analyzed: 96
- Mean accuracy: 58.59%
- Best ticker: USMV (84.76%)
- Worst ticker: NEM (42.85%)

## By Month
- Best month: month_8 (61.66%)
- Worst month: month_1 (54.53%)

## Wrong Predictions
- False positives: 20835 (7.3%)
- False negatives: 52543 (18.3%)

## Key Insights
1. Model accuracy varies significantly by ticker - consider ticker-specific models
2. Seasonal patterns exist - some months have systematically better/worse predictions
3. Market regime (VIX, yield curve) strongly affects prediction quality
4. False positives cluster at prob_up ~= 0.45 - consider a higher entry threshold
5. Feature analysis shows RSI and VOLUME_RATIO differ between correct/incorrect predictions
