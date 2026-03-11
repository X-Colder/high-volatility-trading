"""
Feature engineering for volatility detection and trading signals.
"""
import pandas as pd
import numpy as np
import talib
from typing import List, Optional

class FeatureEngineer:
    def __init__(self, lookback_window: int = 20):
        self.lookback_window = lookback_window
    
    def add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add volatility-related features.
        
        Args:
            df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
            
        Returns:
            DataFrame with added volatility features.
        """
        df = df.copy()
        
        # 1. Average True Range (ATR) - measures volatility
        df['atr'] = talib.ATR(df['high'].astype(float).values, df['low'].astype(float).values, df['close'].astype(float).values, timeperiod=14)
        
        # 2. Bollinger Bands width (volatility indicator)
        df['bb_upper'], df['bb_middle'], df['bb_lower'] = talib.BBANDS(
            df['close'].astype(float).values, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        
        # 3. Rolling standard deviation of returns
        df['returns_std'] = df['returns'].rolling(self.lookback_window).std()
        
        # 4. Historical volatility (annualized)
        df['hist_volatility'] = df['log_returns'].rolling(self.lookback_window).std() * np.sqrt(252)
        
        # 5. High-Low range normalized
        df['hl_range'] = (df['high'] - df['low']) / df['close']
        df['hl_range_sma'] = df['hl_range'].rolling(self.lookback_window).mean()
        
        return df
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add common technical indicators."""
        df = df.copy()
        
        # RSI
        df['rsi'] = talib.RSI(df['close'].astype(float).values, timeperiod=14)
        
        # MACD
        df['macd'], df['macd_signal'], df['macd_hist'] = talib.MACD(
            df['close'].astype(float).values, fastperiod=12, slowperiod=26, signalperiod=9)
        
        # Moving averages
        df['sma_20'] = talib.SMA(df['close'].astype(float).values, timeperiod=20)
        df['sma_50'] = talib.SMA(df['close'].astype(float).values, timeperiod=50)
        df['sma_cross'] = df['sma_20'] - df['sma_50']
        
        # Volume indicators
        df['volume_sma'] = talib.SMA(df['volume'].astype(float).values, timeperiod=20)
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # Price rate of change
        df['roc'] = talib.ROC(df['close'].astype(float).values, timeperiod=10)
        
        return df
    
    def add_target(self, df: pd.DataFrame, future_bars: int = 5) -> pd.DataFrame:
        """
        Add target variable: future return over next N bars.
        """
        df = df.copy()
        # Future return (close price after N bars / current close - 1)
        df['future_close'] = df['close'].shift(-future_bars)
        df['future_return'] = (df['future_close'] / df['close']) - 1
        
        # Binary target: 1 if future return > threshold, else 0
        threshold = 0.02  # 2%
        df['target_binary'] = (df['future_return'] > threshold).astype(int)
        
        return df
    
    def generate_features(self, df: pd.DataFrame, add_target: bool = True) -> pd.DataFrame:
        """Generate all features."""
        df = self.add_volatility_features(df)
        df = self.add_technical_indicators(df)
        if add_target:
            df = self.add_target(df)
        # Drop rows with NaN values (due to rolling windows and indicators)
        df = df.dropna()
        return df


if __name__ == "__main__":
    # Example usage
    import yfinance as yf
    
    # Fetch sample data
    ticker = yf.Ticker("AAPL")
    df = ticker.history(start="2023-01-01", end="2023-06-01", interval="1d")
    df.columns = [col.lower() for col in df.columns]
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    
    fe = FeatureEngineer(lookback_window=20)
    df_feat = fe.generate_features(df)
    
    print("Feature columns:", df_feat.columns.tolist())
    print("Shape:", df_feat.shape)
    print(df_feat[['close', 'atr', 'bb_width', 'hist_volatility', 'rsi', 'future_return']].head())