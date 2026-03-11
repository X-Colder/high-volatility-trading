#!/bin/bash
# Setup script for High Volatility Trading System

echo "Setting up High Volatility Trading System..."
echo "============================================"

# Check Python version
python_version=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Python version: $python_version"

# Create virtual environment (optional)
read -p "Create virtual environment? (y/n): " create_venv
if [[ $create_venv == "y" || $create_venv == "Y" ]]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    echo "Virtual environment activated."
fi

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check for TA-Lib (optional but recommended)
if ! python3 -c "import talib" 2>/dev/null; then
    echo "TA-Lib not found. Installing..."
    
    # Try different installation methods based on OS
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        brew install ta-lib
        pip install TA-Lib
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        echo "Please install TA-Lib manually:"
        echo "  sudo apt-get update"
        echo "  sudo apt-get install ta-lib"
        echo "  pip install TA-Lib"
    else
        echo "Please install TA-Lib manually for your OS."
        echo "See: https://github.com/mrjbq7/ta-lib#dependencies"
    fi
else
    echo "TA-Lib is already installed."
fi

# Create necessary directories
echo "Creating project directories..."
mkdir -p data models logs

# Test data fetching
echo "Testing data fetching..."
python3 -c "
import sys
sys.path.append('src')
from data_fetcher import DataFetcher
fetcher = DataFetcher('AAPL', '2023-01-01', '2023-01-10', '1d')
df = fetcher.fetch()
print(f'Successfully fetched {len(df)} rows of AAPL data')
print('Columns:', df.columns.tolist())
"

echo ""
echo "Setup complete!"
echo "================"
echo "Next steps:"
echo "1. Review config/config.yaml for settings"
echo "2. Run exploratory analysis: cd notebooks && python exploratory_analysis.py"
echo "3. Run full pipeline: python run_pipeline.py"
echo "4. Try ML-based signals: python run_pipeline.py --ml"
echo ""
echo "For tick data analysis, change interval in config to '1m' or '1h'."