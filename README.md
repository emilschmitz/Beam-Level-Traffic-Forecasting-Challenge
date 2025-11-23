# My Submission to the Spatio-Temporal Beam-Level Traffic Forecasting Challenge 📶

[Competition Link](https://zindi.africa/competitions/spatio-temporal-beam-level-traffic-forecasting-challenge)

## Overview

Welcome to my repository for the Spatio-Temporal Beam-Level Traffic Forecasting Challenge on Zindi. I didn't win the competition, but I learned a lot working with complex datasets and building predictive models under a tight deadline.

## My Approach

I started by experimenting with XGBoost and ended up creating a complex model with over 100 features. I used polars for feature engineering to speed up the process. However, after some testing, I realized that a simpler model actually performed better on my validation set.

So, for my final submission, I went with an ensemble of a linear model and quintiles of historical data. Since the competition involved predicting data far into the future, I thought a simpler model might generalize better over such a long period.

## Results

My model didn't make it to the top, achieving 0.256 MSE vs the winning 0.226, but the experience was really valuable! I'm excited to see how the winning teams approached the problem—many seemed to use gradient boosting ([here's a discussion about it](https://zindi.africa/competitions/spatio-temporal-beam-level-traffic-forecasting-challenge/discussions/22909)).

## Visualizations 📊

I've created comprehensive visualizations to analyze the traffic patterns and model performance:

### Quick Start

Generate demo visualizations with sample data:
```bash
python visualizations_demo.py
```

This creates:
- **overview_dashboard.png** - Multi-panel dashboard showing traffic patterns, distributions, and trends
- **forecast_comparison.png** - Visualization of forecasting performance with confidence intervals

### Using Real Data

If you have the original competition data in the `input-data/` directory, you can generate detailed analysis:
```bash
python visualizations.py
```

This generates:
1. **Temporal Heatmap** - Shows traffic patterns across beams over time
2. **Station Comparison** - Compares traffic across different base stations
3. **Temporal Patterns** - Analyzes daily, weekly, and hourly patterns
4. **Beam Distribution** - Shows distribution of traffic across beams
5. **Multivariate Analysis** - Explores relationships between different metrics

All visualizations are saved in the `visualizations/` directory as high-resolution PNG files.

## Repository Structure

- `visualizations.py` - Full visualization suite (requires real data)
- `visualizations_demo.py` - Demo with generated sample data
- `train*.py` / `train*.ipynb` - Training scripts and notebooks
- `exploratory_data_analysis.ipynb` - Initial EDA
- `xgboost_*.py` / `xgboost_*.ipynb` - XGBoost experiments
- `utils.py` - Utility functions
- `visualizations/` - Generated visualization outputs

## Note

The code in this repo isn't the cleanest. I was working quickly to meet the deadline, so it doesn't strictly follow clean coding practices. 
