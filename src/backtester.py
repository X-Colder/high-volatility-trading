"""
Backtesting engine for volatility breakout strategy.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

class Backtester:
    def __init__(self, 
                 initial_capital: float = 10000.0,
                 position_size: float = 0.1,
                 commission: float = 0.001):
        """
        Args:
            initial_capital: Starting capital
            position_size: Fraction of capital to risk per trade
            commission: Trading commission as fraction (e.g., 0.001 = 0.1%)
        """
        self.initial_capital = initial_capital
        self.position_size = position_size
        self.commission = commission
        self.results = None
        
    def run_backtest(self, 
                     df: pd.DataFrame, 
                     signals_df: pd.DataFrame) -> Dict:
        """
        Run backtest on historical data with signals.
        
        Args:
            df: DataFrame with price data (must have 'close' column)
            signals_df: DataFrame with signals (from SignalGenerator)
            
        Returns:
            Dictionary containing backtest results
        """
        # Merge data
        backtest_df = df.copy()
        backtest_df = backtest_df.join(signals_df[['signal', 'entry_price', 'stop_loss', 'take_profit']])
        backtest_df['signal'] = backtest_df['signal'].fillna(0)
        
        # Initialize tracking variables
        capital = self.initial_capital
        position = 0  # Number of shares held
        entry_price = 0
        stop_loss = 0
        take_profit = 0
        trades = []
        
        # Track portfolio value over time
        portfolio_values = []
        dates = []
        
        for i, (idx, row) in enumerate(backtest_df.iterrows()):
            current_price = row['close']
            signal = row['signal']
            
            # Check for exit conditions if in position
            if position != 0:
                # Check stop loss
                if (position > 0 and current_price <= stop_loss) or \
                   (position < 0 and current_price >= stop_loss):
                    # Stop loss hit
                    exit_reason = 'stop_loss'
                    exit_price = stop_loss
                # Check take profit
                elif (position > 0 and current_price >= take_profit) or \
                     (position < 0 and current_price <= take_profit):
                    # Take profit hit
                    exit_reason = 'take_profit'
                    exit_price = take_profit
                else:
                    exit_reason = None
                
                if exit_reason:
                    # Close position
                    if position > 0:
                        pnl = (exit_price - entry_price) * position
                    else:
                        pnl = (entry_price - exit_price) * abs(position)
                    
                    # Apply commission
                    pnl -= (abs(position) * entry_price + abs(position) * exit_price) * self.commission
                    
                    capital += pnl
                    
                    # Record trade
                    trades.append({
                        'entry_date': entry_date,
                        'exit_date': idx,
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'position': position,
                        'pnl': pnl,
                        'return': pnl / (abs(position) * entry_price),
                        'exit_reason': exit_reason
                    })
                    
                    position = 0
                    entry_price = 0
                    stop_loss = 0
                    take_profit = 0
            
            # Check for new entry signal if not in position
            if position == 0 and signal != 0:
                # Calculate position size based on capital
                risk_amount = capital * self.position_size
                position_size_shares = int(risk_amount / current_price)
                if position_size_shares == 0:
                    position_size_shares = 1
                
                if signal == 1:  # Long
                    position = position_size_shares
                elif signal == -1:  # Short
                    position = -position_size_shares
                
                entry_price = current_price
                entry_date = idx
                
                # Use predefined stop loss and take profit if available
                if not pd.isna(row['stop_loss']) and not pd.isna(row['take_profit']):
                    stop_loss = row['stop_loss']
                    take_profit = row['take_profit']
                else:
                    # Default values
                    if signal == 1:
                        stop_loss = entry_price * 0.98
                        take_profit = entry_price * 1.04
                    else:
                        stop_loss = entry_price * 1.02
                        take_profit = entry_price * 0.96
            
            # Calculate portfolio value at this timestamp
            position_value = position * current_price if position != 0 else 0
            portfolio_value = capital + position_value
            portfolio_values.append(portfolio_value)
            dates.append(idx)
        
        # Close any open position at the end
        if position != 0:
            exit_price = backtest_df.iloc[-1]['close']
            if position > 0:
                pnl = (exit_price - entry_price) * position
            else:
                pnl = (entry_price - exit_price) * abs(position)
            
            pnl -= (abs(position) * entry_price + abs(position) * exit_price) * self.commission
            capital += pnl
            
            trades.append({
                'entry_date': entry_date,
                'exit_date': backtest_df.index[-1],
                'entry_price': entry_price,
                'exit_price': exit_price,
                'position': position,
                'pnl': pnl,
                'return': pnl / (abs(position) * entry_price),
                'exit_reason': 'end_of_period'
            })
        
        # Create results dictionary
        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
        
        # Calculate performance metrics
        portfolio_series = pd.Series(portfolio_values, index=dates)
        returns = portfolio_series.pct_change().fillna(0)
        
        results = {
            'initial_capital': self.initial_capital,
            'final_capital': capital,
            'total_return': (capital - self.initial_capital) / self.initial_capital,
            'portfolio_values': portfolio_series,
            'returns': returns,
            'trades': trades_df,
            'num_trades': len(trades),
            'winning_trades': len(trades_df[trades_df['pnl'] > 0]) if not trades_df.empty else 0,
            'losing_trades': len(trades_df[trades_df['pnl'] < 0]) if not trades_df.empty else 0,
        }
        
        # Calculate additional metrics if there are trades
        if not trades_df.empty:
            results['win_rate'] = results['winning_trades'] / results['num_trades']
            results['avg_win'] = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if results['winning_trades'] > 0 else 0
            results['avg_loss'] = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if results['losing_trades'] > 0 else 0
            results['profit_factor'] = abs(results['avg_win'] * results['winning_trades'] / 
                                         (results['avg_loss'] * results['losing_trades'])) if results['losing_trades'] > 0 else float('inf')
            results['max_drawdown'] = self.calculate_max_drawdown(portfolio_series)
            results['sharpe_ratio'] = self.calculate_sharpe_ratio(returns)
        
        self.results = results
        return results
    
    def calculate_max_drawdown(self, portfolio_series: pd.Series) -> float:
        """Calculate maximum drawdown."""
        cumulative = (portfolio_series / portfolio_series.iloc[0])
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate annualized Sharpe ratio."""
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        if len(excess_returns) < 2:
            return 0
        sharpe = np.sqrt(252) * excess_returns.mean() / (excess_returns.std() + 1e-8)
        return sharpe
    
    def plot_results(self, save_path: Optional[str] = None):
        """Plot backtest results."""
        if self.results is None:
            raise ValueError("Run backtest first.")
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # Portfolio value
        ax1 = axes[0]
        self.results['portfolio_values'].plot(ax=ax1, title='Portfolio Value', color='blue')
        ax1.axhline(y=self.initial_capital, color='gray', linestyle='--', alpha=0.5)
        ax1.set_ylabel('Value ($)')
        ax1.grid(True, alpha=0.3)
        
        # Drawdown
        ax2 = axes[1]
        cumulative = self.results['portfolio_values'] / self.results['portfolio_values'].iloc[0]
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        drawdown.plot(ax=ax2, title='Drawdown', color='red')
        ax2.fill_between(drawdown.index, drawdown.values, 0, color='red', alpha=0.3)
        ax2.set_ylabel('Drawdown')
        ax2.grid(True, alpha=0.3)
        
        # Returns distribution
        ax3 = axes[2]
        if not self.results['trades'].empty:
            returns = self.results['trades']['return']
            ax3.hist(returns, bins=30, edgecolor='black', alpha=0.7)
            ax3.axvline(x=0, color='red', linestyle='--')
            ax3.set_title('Trade Returns Distribution')
            ax3.set_xlabel('Return')
            ax3.set_ylabel('Frequency')
            ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()
        
    def print_summary(self):
        """Print backtest summary."""
        if self.results is None:
            print("No results to show. Run backtest first.")
            return
        
        print("=" * 50)
        print("BACKTEST SUMMARY")
        print("=" * 50)
        print(f"Initial Capital: ${self.results['initial_capital']:,.2f}")
        print(f"Final Capital: ${self.results['final_capital']:,.2f}")
        print(f"Total Return: {self.results['total_return']*100:.2f}%")
        print(f"Number of Trades: {self.results['num_trades']}")
        
        if self.results['num_trades'] > 0:
            print(f"Win Rate: {self.results['win_rate']*100:.1f}%")
            print(f"Winning Trades: {self.results['winning_trades']}")
            print(f"Losing Trades: {self.results['losing_trades']}")
            print(f"Average Win: ${self.results['avg_win']:.2f}")
            print(f"Average Loss: ${self.results['avg_loss']:.2f}")
            print(f"Profit Factor: {self.results['profit_factor']:.2f}")
            print(f"Max Drawdown: {self.results['max_drawdown']*100:.2f}%")
            print(f"Sharpe Ratio: {self.results['sharpe_ratio']:.2f}")
        print("=" * 50)


if __name__ == "__main__":
    # Example usage
    import yfinance as yf
    from feature_engineer import FeatureEngineer
    from signal_generator import SignalGenerator
    
    # Fetch data
    ticker = yf.Ticker("AAPL")
    df = ticker.history(start="2023-01-01", end="2023-06-01", interval="1d")
    df.columns = [col.lower() for col in df.columns]
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    
    # Generate features and signals
    fe = FeatureEngineer(lookback_window=20)
    df_feat = fe.generate_features(df, add_target=False)
    
    sg = SignalGenerator(volatility_threshold=2.0, indicator='atr')
    signals = sg.generate_signals(df_feat)
    
    # Run backtest
    bt = Backtester(initial_capital=10000, position_size=0.1)
    results = bt.run_backtest(df_feat, signals)
    
    bt.print_summary()
    bt.plot_results()