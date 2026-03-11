"""
Data fetcher for high-frequency or daily data.
Supports yfinance for daily/hourly/minute data.
For tick data, consider other sources (Alpaca, IB, etc.)
"""
import yfinance as yf
import pandas as pd
import numpy as np
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataFetcher:
    def __init__(self, symbol: str, start_date: str, end_date: str, interval: str = "1d"):
        """
        Initialize data fetcher.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            interval: Data interval ('1d', '1h', '1m', etc.)
        """
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.interval = interval
        self.data = None
        
    def fetch(self) -> pd.DataFrame:
        """Fetch data from yfinance."""
        logger.info(f"Fetching {self.symbol} data from {self.start_date} to {self.end_date} ({self.interval})")
        ticker = yf.Ticker(self.symbol)
        df = ticker.history(start=self.start_date, end=self.end_date, interval=self.interval)
        if df.empty:
            raise ValueError(f"No data retrieved for {self.symbol}. Check symbol and date range.")
        
        # Ensure datetime index
        df.index = pd.to_datetime(df.index)
        # Rename columns to lowercase
        df.columns = [col.lower() for col in df.columns]
        # Add returns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        self.data = df
        logger.info(f"Fetched {len(df)} rows.")
        return df
    
    def save_to_csv(self, path: str):
        """Save data to CSV."""
        if self.data is None:
            self.fetch()
        self.data.to_csv(path)
        logger.info(f"Data saved to {path}")
    
    def load_from_csv(self, path: str) -> pd.DataFrame:
        """Load data from CSV."""
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        self.data = df
        return df


if __name__ == "__main__":
    # Example usage
    fetcher = DataFetcher("AAPL", "2023-01-01", "2023-12-31", "1d")
    df = fetcher.fetch()
    print(df.head())
    print(df.tail())