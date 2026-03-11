"""
Exploratory analysis for high volatility trading.
Can be run in Jupyter notebook or as a script.
"""
import sys
sys.path.append('../src')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from data_fetcher import DataFetcher
from feature_engineer import FeatureEngineer

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def fetch_and_explore(symbol="AAPL", start="2023-01-01", end="2023-12-31", interval="1d"):
    """Fetch data and perform exploratory analysis."""
    
    print(f"Fetching {symbol} data from {start} to {end} ({interval})...")
    fetcher = DataFetcher(symbol, start, end, interval)
    df = fetcher.fetch()
    
    print(f"\nData shape: {df.shape}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print("\nColumns:", df.columns.tolist())
    print("\nSample data:")
    print(df.head())
    
    # Basic statistics
    print("\n" + "="*50)
    print("BASIC STATISTICS")
    print("="*50)
    print(df[['open', 'high', 'low', 'close', 'volume', 'returns']].describe())
    
    # Check for missing values
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Plot price and volume
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Price chart
    ax1 = axes[0]
    ax1.plot(df.index, df['close'], label='Close Price', linewidth=2)
    ax1.set_title(f'{symbol} Price Chart', fontsize=14)
    ax1.set_ylabel('Price ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Returns distribution
    ax2 = axes[1]
    returns = df['returns'].dropna()
    ax2.hist(returns, bins=50, edgecolor='black', alpha=0.7)
    ax2.axvline(x=returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.4f}')
    ax2.axvline(x=returns.std(), color='green', linestyle='--', label=f'Std: {returns.std():.4f}')
    ax2.set_title('Daily Returns Distribution', fontsize=14)
    ax2.set_xlabel('Return')
    ax2.set_ylabel('Frequency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Volume
    ax3 = axes[2]
    ax3.bar(df.index, df['volume'], alpha=0.7)
    ax3.set_title('Volume', fontsize=14)
    ax3.set_ylabel('Volume')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Volatility analysis
    print("\n" + "="*50)
    print("VOLATILITY ANALYSIS")
    print("="*50)
    
    # Calculate rolling volatility
    df['rolling_vol_20'] = df['returns'].rolling(20).std() * np.sqrt(252)
    df['rolling_vol_60'] = df['returns'].rolling(60).std() * np.sqrt(252)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    ax1 = axes[0]
    ax1.plot(df.index, df['rolling_vol_20'], label='20-day Volatility', linewidth=2)
    ax1.plot(df.index, df['rolling_vol_60'], label='60-day Volatility', linewidth=2)
    ax1.axhline(y=df['rolling_vol_20'].mean(), color='red', linestyle='--', alpha=0.5, label=f'Mean: {df["rolling_vol_20"].mean():.2f}')
    ax1.set_title(f'{symbol} Historical Volatility', fontsize=14)
    ax1.set_ylabel('Annualized Volatility')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Volatility vs Returns scatter
    ax2 = axes[1]
    scatter = ax2.scatter(df['rolling_vol_20'], df['returns'], 
                         c=df.index, cmap='viridis', alpha=0.6, s=20)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.axvline(x=df['rolling_vol_20'].mean(), color='red', linestyle='--', alpha=0.5)
    ax2.set_title('Volatility vs Returns', fontsize=14)
    ax2.set_xlabel('20-day Volatility')
    ax2.set_ylabel('Daily Return')
    ax2.grid(True, alpha=0.3)
    
    plt.colorbar(scatter, ax=ax2, label='Date')
    plt.tight_layout()
    plt.show()
    
    print(f"Average 20-day volatility: {df['rolling_vol_20'].mean():.2%}")
    print(f"Maximum 20-day volatility: {df['rolling_vol_20'].max():.2%}")
    print(f"Minimum 20-day volatility: {df['rolling_vol_20'].min():.2%}")
    
    # High volatility days analysis
    volatility_threshold = df['rolling_vol_20'].quantile(0.75)
    high_vol_days = df[df['rolling_vol_20'] > volatility_threshold]
    print(f"\nHigh volatility days (>{volatility_threshold:.2%}): {len(high_vol_days)}")
    
    if len(high_vol_days) > 0:
        print("\nReturns on high volatility days:")
        print(f"  Mean: {high_vol_days['returns'].mean():.4f}")
        print(f"  Std: {high_vol_days['returns'].std():.4f}")
        print(f"  Positive: {(high_vol_days['returns'] > 0).sum()} / {len(high_vol_days)}")
        
        # Next day returns after high volatility
        next_day_returns = []
        for idx in high_vol_days.index:
            next_idx = df.index[df.index.get_loc(idx) + 1] if df.index.get_loc(idx) + 1 < len(df) else None
            if next_idx:
                next_day_returns.append(df.loc[next_idx, 'returns'])
        
        if next_day_returns:
            next_day_returns = pd.Series(next_day_returns)
            print(f"\nNext day returns after high volatility:")
            print(f"  Mean: {next_day_returns.mean():.4f}")
            print(f"  Std: {next_day_returns.std():.4f}")
            print(f"  Positive: {(next_day_returns > 0).sum()} / {len(next_day_returns)}")
    
    return df

def analyze_features(df):
    """Generate and analyze features."""
    print("\n" + "="*50)
    print("FEATURE ENGINEERING")
    print("="*50)
    
    fe = FeatureEngineer(lookback_window=20)
    df_feat = fe.generate_features(df, add_target=True)
    
    print(f"Generated {len(df_feat.columns)} features")
    print("\nFeature columns:")
    for i, col in enumerate(df_feat.columns, 1):
        print(f"{i:3}. {col}")
    
    # Correlation analysis
    numeric_cols = df_feat.select_dtypes(include=[np.number]).columns
    corr_matrix = df_feat[numeric_cols].corr()
    
    # Correlation with target
    if 'future_return' in df_feat.columns:
        target_corr = corr_matrix['future_return'].sort_values(ascending=False)
        print("\n" + "="*50)
        print("CORRELATION WITH FUTURE RETURN")
        print("="*50)
        print(target_corr.head(10))
        print("\n" + "-"*50)
        print(target_corr.tail(10))
    
    # Plot feature distributions
    feature_cols = ['atr', 'bb_width', 'hist_volatility', 'rsi', 'macd', 'volume_ratio']
    available_cols = [col for col in feature_cols if col in df_feat.columns]
    
    if available_cols:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        
        for i, col in enumerate(available_cols[:6]):
            ax = axes[i]
            ax.hist(df_feat[col].dropna(), bins=50, edgecolor='black', alpha=0.7)
            ax.set_title(col, fontsize=12)
            ax.set_xlabel('Value')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    return df_feat

if __name__ == "__main__":
    # Run exploratory analysis
    symbol = "AAPL"
    start = "2023-01-01"
    end = "2023-12-31"
    
    df = fetch_and_explore(symbol, start, end)
    df_feat = analyze_features(df)
    
    print("\nAnalysis complete!")