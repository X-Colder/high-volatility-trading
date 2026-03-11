"""
Signal generation based on volatility breakout.
"""
import pandas as pd
import numpy as np
from typing import Tuple, Optional

class SignalGenerator:
    def __init__(self, 
                 volatility_threshold: float = 2.0,
                 lookback_window: int = 20,
                 indicator: str = 'atr'):
        """
        Args:
            volatility_threshold: Number of standard deviations above mean to trigger signal
            lookback_window: Window for rolling volatility calculation
            indicator: Which indicator to use ('atr', 'bb_width', 'returns_std')
        """
        self.volatility_threshold = volatility_threshold
        self.lookback_window = lookback_window
        self.indicator = indicator
        
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate entry/exit signals based on volatility breakout.
        
        Returns DataFrame with columns:
            'signal': 1 for long, -1 for short, 0 for hold
            'entry_price': price at signal
            'stop_loss': stop loss price
            'take_profit': take profit price
        """
        df = df.copy()
        
        # Calculate volatility z-score
        if self.indicator == 'atr':
            vol_series = df['atr']
        elif self.indicator == 'bb_width':
            vol_series = df['bb_width']
        elif self.indicator == 'returns_std':
            vol_series = df['returns_std']
        else:
            raise ValueError(f"Unknown indicator: {self.indicator}")
        
        # Z-score of volatility (relative to recent history)
        vol_mean = vol_series.rolling(self.lookback_window).mean()
        vol_std = vol_series.rolling(self.lookback_window).std()
        vol_zscore = (vol_series - vol_mean) / (vol_std + 1e-8)
        
        # Generate signals
        signals = pd.Series(0, index=df.index)
        entry_prices = pd.Series(np.nan, index=df.index)
        stop_losses = pd.Series(np.nan, index=df.index)
        take_profits = pd.Series(np.nan, index=df.index)
        
        # Long signal: volatility spikes above threshold AND price above SMA (optional)
        long_condition = (vol_zscore > self.volatility_threshold)  # & (df['close'] > df['sma_20'])
        # Short signal: volatility spikes above threshold AND price below SMA (optional)
        short_condition = (vol_zscore > self.volatility_threshold)  # & (df['close'] < df['sma_20'])
        
        signals[long_condition] = 1
        signals[short_condition] = -1
        
        # Entry price is the close price at signal
        entry_prices[signals != 0] = df['close'][signals != 0]
        
        # Calculate stop loss and take profit prices
        for idx in df.index[signals != 0]:
            signal = signals[idx]
            entry = entry_prices[idx]
            if signal == 1:  # Long
                stop_losses[idx] = entry * (1 - 0.02)  # 2% stop loss
                take_profits[idx] = entry * (1 + 0.04)  # 4% take profit
            elif signal == -1:  # Short
                stop_losses[idx] = entry * (1 + 0.02)  # Stop loss above entry for short
                take_profits[idx] = entry * (1 - 0.04)  # Take profit below entry
        
        # Create signals DataFrame
        signals_df = pd.DataFrame({
            'signal': signals,
            'entry_price': entry_prices,
            'stop_loss': stop_losses,
            'take_profit': take_profits
        }, index=df.index)
        
        # Add volatility metrics
        signals_df['vol_zscore'] = vol_zscore
        signals_df['volatility'] = vol_series
        
        return signals_df
    
    def generate_machine_learning_signals(self, 
                                         df: pd.DataFrame, 
                                         model, 
                                         feature_columns: list,
                                         threshold: float = 0.5) -> pd.DataFrame:
        """
        Generate signals using a trained ML model.
        
        Args:
            df: DataFrame with features
            model: Trained classifier (predicts probability of positive return)
            feature_columns: List of feature column names
            threshold: Probability threshold for taking long position
            
        Returns:
            Signals DataFrame
        """
        # Ensure features are present
        X = df[feature_columns].copy()
        # Handle NaN
        X = X.fillna(method='ffill').fillna(0)
        
        # Predict probabilities
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)[:, 1]
        else:
            proba = model.predict(X)
        
        # Generate signals based on probability threshold
        signals = pd.Series(0, index=df.index)
        signals[proba > threshold] = 1  # Long
        signals[proba < (1 - threshold)] = -1  # Short (if binary classification supports)
        
        # Create signals DataFrame
        signals_df = pd.DataFrame({
            'signal': signals,
            'entry_price': df['close'],
            'probability': proba
        }, index=df.index)
        
        return signals_df


if __name__ == "__main__":
    # Example usage
    import yfinance as yf
    from feature_engineer import FeatureEngineer
    
    # Fetch and prepare data
    ticker = yf.Ticker("AAPL")
    df = ticker.history(start="2023-01-01", end="2023-06-01", interval="1d")
    df.columns = [col.lower() for col in df.columns]
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    
    fe = FeatureEngineer(lookback_window=20)
    df_feat = fe.generate_features(df, add_target=False)
    
    # Generate signals
    sg = SignalGenerator(volatility_threshold=2.0, indicator='atr')
    signals = sg.generate_signals(df_feat)
    
    print("Signal counts:")
    print(signals['signal'].value_counts())
    print("\nSample signals:")
    print(signals[signals['signal'] != 0].head())