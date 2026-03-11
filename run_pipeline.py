#!/usr/bin/env python3
"""
Main pipeline for high volatility trading system.
Runs data fetching, feature engineering, signal generation, backtesting, and model training.
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
import yaml
import argparse
from datetime import datetime
import logging

from data_fetcher import DataFetcher
from feature_engineer import FeatureEngineer
from signal_generator import SignalGenerator
from backtester import Backtester
from train_model import ModelTrainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config(config_path: str = 'config/config.yaml') -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def run_pipeline(config: dict, use_ml: bool = False):
    """
    Run complete trading pipeline.
    
    Args:
        config: Configuration dictionary
        use_ml: Whether to use ML model for signals (otherwise rule-based)
    """
    logger.info("Starting high volatility trading pipeline")
    
    # 1. Fetch data
    logger.info("Step 1: Fetching data")
    data_config = config['data']
    fetcher = DataFetcher(
        symbol=data_config['symbol'],
        start_date=data_config['start_date'],
        end_date=data_config['end_date'],
        interval=data_config['interval']
    )
    df = fetcher.fetch()
    
    # Save raw data
    os.makedirs('data', exist_ok=True)
    raw_data_path = f"data/{data_config['symbol']}_{data_config['start_date']}_{data_config['end_date']}_raw.csv"
    fetcher.save_to_csv(raw_data_path)
    
    # 2. Feature engineering
    logger.info("Step 2: Feature engineering")
    vol_config = config['volatility']
    fe = FeatureEngineer(lookback_window=vol_config['lookback_window'])
    
    if use_ml:
        # For ML, we need target variable
        df_feat = fe.generate_features(df, add_target=True)
        # Save features
        features_path = f"data/{data_config['symbol']}_features.csv"
        df_feat.to_csv(features_path)
        logger.info(f"Features saved to {features_path}")
    else:
        # For rule-based, no target needed
        df_feat = fe.generate_features(df, add_target=False)
    
    # 3. Signal generation
    logger.info("Step 3: Generating signals")
    if use_ml:
        # Train ML model
        logger.info("Training ML model...")
        trainer = ModelTrainer(model_type='random_forest')
        X, y = trainer.prepare_data(df_feat)
        
        # Split data (use earlier data for training, later for testing)
        split_idx = int(len(X) * 0.7)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        trainer.train(X_train, y_train, X_test, y_test)
        
        # Save model
        os.makedirs('models', exist_ok=True)
        model_path = f"models/{data_config['symbol']}_model.pkl"
        trainer.save_model(model_path)
        
        # Generate signals using ML model
        sg = SignalGenerator()
        signals = sg.generate_machine_learning_signals(
            df_feat.iloc[split_idx:], 
            trainer.model, 
            trainer.feature_columns,
            threshold=0.6
        )
        
        # Combine with earlier data (no signals for training period)
        early_signals = pd.DataFrame(
            index=df_feat.iloc[:split_idx].index,
            columns=signals.columns
        ).fillna(0)
        signals = pd.concat([early_signals, signals])
        signals = signals.reindex(df_feat.index)
        
    else:
        # Rule-based signals
        sg = SignalGenerator(
            volatility_threshold=vol_config['threshold_multiplier'],
            lookback_window=vol_config['lookback_window'],
            indicator=vol_config['indicator']
        )
        signals = sg.generate_signals(df_feat)
    
    # Save signals
    signals_path = f"data/{data_config['symbol']}_signals.csv"
    signals.to_csv(signals_path)
    logger.info(f"Signals saved to {signals_path}")
    
    # 4. Backtesting
    logger.info("Step 4: Running backtest")
    trading_config = config['trading']
    bt = Backtester(
        initial_capital=10000,
        position_size=trading_config['position_size'],
        commission=0.001
    )
    
    results = bt.run_backtest(df_feat, signals)
    
    # Print summary
    bt.print_summary()
    
    # Save results
    results_path = f"data/{data_config['symbol']}_backtest_results.csv"
    results['portfolio_values'].to_csv(results_path)
    logger.info(f"Portfolio values saved to {results_path}")
    
    if not results['trades'].empty:
        trades_path = f"data/{data_config['symbol']}_trades.csv"
        results['trades'].to_csv(trades_path)
        logger.info(f"Trades saved to {trades_path}")
    
    # 5. Plot results
    logger.info("Step 5: Generating plots")
    plot_path = f"data/{data_config['symbol']}_backtest_plot.png"
    bt.plot_results(save_path=plot_path)
    
    logger.info("Pipeline completed successfully!")
    return results

def main():
    parser = argparse.ArgumentParser(description='High Volatility Trading Pipeline')
    parser.add_argument('--config', default='config/config.yaml', help='Path to config file')
    parser.add_argument('--ml', action='store_true', help='Use ML model for signals')
    parser.add_argument('--symbol', help='Override symbol from config')
    parser.add_argument('--start', help='Override start date')
    parser.add_argument('--end', help='Override end date')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.symbol:
        config['data']['symbol'] = args.symbol
    if args.start:
        config['data']['start_date'] = args.start
    if args.end:
        config['data']['end_date'] = args.end
    
    # Run pipeline
    results = run_pipeline(config, use_ml=args.ml)
    
    # Print final summary
    print("\n" + "="*60)
    print("FINAL PIPELINE SUMMARY")
    print("="*60)
    print(f"Symbol: {config['data']['symbol']}")
    print(f"Period: {config['data']['start_date']} to {config['data']['end_date']}")
    print(f"Interval: {config['data']['interval']}")
    print(f"Strategy: {'ML-based' if args.ml else 'Rule-based'}")
    print(f"Total Return: {results['total_return']*100:.2f}%")
    print(f"Number of Trades: {results['num_trades']}")
    if results['num_trades'] > 0:
        print(f"Win Rate: {results['win_rate']*100:.1f}%")
        print(f"Max Drawdown: {results['max_drawdown']*100:.2f}%")
        print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
    print("="*60)

if __name__ == "__main__":
    main()