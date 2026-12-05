# Exploratory Analysis Summary

## By Ticker
- Total tickers analyzed: 96
- Mean accuracy: 56.43%
- Best ticker: USMV (83.13%)
- Worst ticker: NEM (39.48%)

## By Month
- Best month: month_6 (59.20%)
- Worst month: month_1 (49.01%)

## Wrong Predictions
- False positives: 22431 (7.8%)
- False negatives: 52479 (18.3%)

## Key Insights
1. Model accuracy varies significantly by ticker - consider ticker-specific models
2. Seasonal patterns exist - some months have systematically better/worse predictions
3. Market regime (VIX, yield curve) strongly affects prediction quality
4. False positives cluster at prob_up ~= 0.47 - consider a higher entry threshold
5. Feature analysis shows RSI and VOLUME_RATIO differ between correct/incorrect predictions
