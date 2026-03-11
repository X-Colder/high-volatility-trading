# High Volatility Trading System

A complete project for practicing model building, training, inference, performance analysis, and optimization for high-volatility stock/futures trading.

## Project Overview

This system monitors asset volatility, identifies entry opportunities when volatility increases, executes long/short positions with stop-loss/take-profit rules, and includes a full machine learning pipeline for signal generation.

### Key Features

- **Data Pipeline**: Fetch historical data (daily/hourly/tick) from Yahoo Finance
- **Feature Engineering**: Calculate volatility indicators (ATR, Bollinger Width, historical volatility) and technical indicators
- **Signal Generation**: Rule-based volatility breakout detection + ML-based prediction
- **Backtesting Engine**: Portfolio simulation with realistic trading constraints
- **Model Training**: Random Forest, XGBoost, Logistic Regression for return prediction
- **Performance Analysis**: Sharpe ratio, max drawdown, win rate, profit factor

## Project Structure

```
high_volatility_trading/
├── config/
│   └── config.yaml          # Configuration parameters
├── data/                    # Raw and processed data
├── models/                  # Saved ML models
├── notebooks/               # Exploratory analysis
├── src/                     # Source code
│   ├── data_fetcher.py     # Data fetching from yfinance
│   ├── feature_engineer.py # Feature engineering
│   ├── signal_generator.py # Rule-based and ML signal generation
│   ├── backtester.py       # Backtesting engine
│   └── train_model.py      # ML model training
├── run_pipeline.py         # Main pipeline script
├── requirements.txt        # Python dependencies
└── README.md
```

## Installation

1. Clone or download this project to your local machine.

2. Install dependencies:
```bash
cd high_volatility_trading
pip install -r requirements.txt
```

Note: Some packages may require additional system dependencies. If you encounter issues, install them individually.

## Quick Start

### 1. Run the complete pipeline (rule-based):
```bash
python run_pipeline.py
```

### 2. Run with ML-based signals:
```bash
python run_pipeline.py --ml
```

### 3. Customize parameters:
```bash
python run_pipeline.py --symbol "TSLA" --start "2022-01-01" --end "2023-12-31" --ml
```

### 4. Exploratory analysis:
```bash
cd notebooks
python exploratory_analysis.py
```

## Configuration

Edit `config/config.yaml` to adjust:

- **Data settings**: Symbol, date range, interval (1d, 1h, 1m)
- **Volatility detection**: Lookback window, threshold multiplier, indicator type
- **Trading rules**: Position size, stop-loss/take-profit percentages
- **Model training**: Feature selection, train/test split

## Tick Data vs Daily Data Analysis

### Daily Data (1d)
- **Pros**: Easy to work with, less noisy, lower computational requirements
- **Cons**: Misses intraday volatility patterns, slower signal response
- **Best for**: Initial prototyping, longer-term strategies, learning

### Tick/High-Frequency Data (1m, tick)
- **Pros**: Captures intraday volatility, faster signal generation
- **Cons**: Large data volume, noisy signals, higher computational cost
- **Best for**: High-frequency strategies, intraday trading

### Recommendation for This Project:
**Start with daily data** to validate your approach, then **move to hourly (1h) data** for more granularity while keeping data size manageable. Once the pipeline works well, consider **1-minute data** for high-frequency testing.

## How It Works

### 1. Data Fetching
- Uses `yfinance` to download historical OHLCV data
- Supports daily, hourly, and minute intervals
- Calculates returns and log returns

### 2. Feature Engineering
- **Volatility Features**: ATR, Bollinger Band width, historical volatility, high-low range
- **Technical Indicators**: RSI, MACD, moving averages, volume ratio
- **Target Variable**: Future return over next N periods (for ML)

### 3. Signal Generation

#### Rule-Based Approach:
- Calculates volatility z-score (current vs. rolling history)
- Triggers signal when z-score exceeds threshold
- Direction determined by price relative to moving average

#### ML-Based Approach:
- Trains classifier (Random Forest, XGBoost) to predict future returns
- Uses volatility and technical features as inputs
- Generates signals based on prediction probabilities

### 4. Backtesting
- Simulates trading with realistic constraints
- Tracks portfolio value over time
- Calculates performance metrics:
  - Total return, Sharpe ratio, max drawdown
  - Win rate, profit factor, average win/loss

### 5. Model Training & Optimization
- Multiple model architectures
- Feature importance analysis
- Hyperparameter tuning (to be extended)

## Example Output

```
BACKTEST SUMMARY
==================================================
Initial Capital: $10,000.00
Final Capital: $12,450.50
Total Return: 24.51%
Number of Trades: 47
Win Rate: 61.7%
Winning Trades: 29
Losing Trades: 18
Average Win: $350.25
Average Loss: $180.50
Profit Factor: 3.12
Max Drawdown: 8.45%
Sharpe Ratio: 1.85
==================================================
```

## Extending the Project

### 1. Add More Data Sources
- Replace `yfinance` with Alpaca, IBKR, or custom tick databases
- Add fundamental data (earnings, news sentiment)
- Incorporate alternative data (social media, options flow)

### 2. Enhance Feature Engineering
- Add more technical indicators
- Create market regime detection features
- Implement Fourier transforms for cycle analysis

### 3. Improve Signal Generation
- Experiment with deep learning models (LSTM, Transformer)
- Implement reinforcement learning for position sizing
- Add risk management features (VaR, CVaR)

### 4. Advanced Backtesting
- Add slippage and market impact models
- Implement walk-forward analysis
- Add Monte Carlo simulation for robustness testing

### 5. Real-Time Trading
- Connect to live trading APIs (Alpaca, Interactive Brokers)
- Implement real-time data streaming
- Add automated execution and monitoring

## Common Issues & Solutions

1. **`yfinance` errors**: Update to latest version or use alternative data source
2. **Missing TA-Lib**: Install TA-Lib: `brew install ta-lib` (macOS) or use prebuilt binaries
3. **Memory issues with tick data**: Start with daily data, then scale up gradually
4. **Overfitting in ML models**: Use proper cross-validation, feature selection, regularization

## Next Steps

1. Run the pipeline with default settings to ensure everything works
2. Modify `config/config.yaml` for your preferred symbols and parameters
3. Experiment with different volatility indicators and thresholds
4. Compare rule-based vs ML-based approaches
5. Extend to multiple assets and portfolio optimization

## Disclaimer

This project is for **educational and research purposes only**. The strategies presented are not financial advice. Past performance does not guarantee future results. Always paper trade before using real money, and consult with a financial professional.

## License

MIT License - feel free to use, modify, and distribute.