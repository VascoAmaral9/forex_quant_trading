# Forex Quantitative Trading System

A machine learning-based forex trading system for EUR/USD that uses Artificial Neural Networks (ANN) and Support Vector Machines (SVM) to predict price movements based on Logaritmic price variation and Incremental Weighted Moving Average (IWMA) transformation.

## Overview

This project implements a quantitative trading system that:
- Processes minute-level EUR/USD forex data from 2004-2020
- Calculates a Logaritmic Price variation and appllies an IWMA (Incremental Weighted Moving Average) transformation
- Trains ANN and SVM models to predict future price movements
- Simulates trading strategies with realistic parameters (spread, balance management)
- Provides performance metrics and visualizations

## Project Structure

```
├── ann.py                      # Main ANN model training script
├── ann_12.py                   # 12-hour ANN variant
├── ann_SIDE.py                 # Sideways market ANN variant
├── svm.py                      # SVM model training script
├── simulator.py                # Trading strategy simulator
├── simulator_12.py             # 12-hour simulator variant
├── simulator_SIDE.py           # Sideways market simulator
├── simulator_FINAL.py          # Final production simulator
├── data_preparation_12.py      # Data preprocessing (12-hour)
├── data_preparation_1330.py    # Data preprocessing (13:30 target)
├── data_preparation_svm12.py   # SVM data preprocessing
├── HyperParameters.py          # ANN hyperparameters
├── HyperParameters_12.py       # 12-hour variant hyperparameters
├── HyperParameters_SIDE.py     # Sideways market hyperparameters
├── HyperParameters_SVM.py      # SVM hyperparameters
├── SimulationParameters.py     # Trading simulation settings
├── Data/                       # Historical forex data
│   └── EURUSD/                 # EUR/USD price data (2004-2020)
├── Models/                     # Trained model checkpoints
└── pyproject.toml             # Project dependencies
```

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for fast Python package management.

### Prerequisites

- Python 3.8 or higher
- uv package manager

### Install with uv

```bash
# Install dependencies
uv sync

# Or if you don't have uv installed yet:
pip install uv
uv sync
```

### Traditional pip installation

```bash
pip install -e .
```

## Dependencies

- **TensorFlow** - Deep learning framework for ANN/LSTM models
- **scikit-learn** - Machine learning library for SVM models
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **plotly** - Interactive visualizations

## Usage

### 1. Data Preparation

Process raw forex data and calculate IWMA indicators:

```bash
python data_preparation_12.py
```

This creates:
- `Data/EURUSD/Vectors30MIN/prices_12.csv` - 30-minute resampled prices
- `Data/EURUSD/Vectors30MIN/IWMA_12.csv` - IWMA indicators

### 2. Train ANN Model

```bash
python ann.py
```

Key hyperparameters (edit `HyperParameters.py`):
- Training range: 2341 samples
- Testing range: 260 samples
- Learning rate: 0.00001
- Epochs: 100
- Batch size: 8
- Hidden layer neurons: 18
- Activation: tanh
- Dropout: 0.2

### 3. Train SVM Model

```bash
python svm.py
```

### 4. Run Trading Simulation

```bash
python simulator.py
```

Simulation parameters (edit `SimulationParameters.py`):
- Initial balance: $100,000
- Volume/balance ratio: 0.0001
- Spread: 1 pip
- Minimum lot size: 0.01
- Price per lot: $10

## Key Concepts

### IWMA (Incremental Weighted Moving Average)

A custom indicator that calculates the weighted average of log returns throughout the trading day, providing a measure of intraday momentum and direction.

### Trading Strategies

1. **Strategy A**: Trades every signal from the model
2. **Strategy B**: Only trades when IWMA prediction increases on positive IWMA levels (normalised) or vice-versa
3. **Strategy C**: Like Strategy B but also allows positive trades in negative IWMA values if the predicted difference crosses a defined treshold

### Performance Metrics

- **Accuracy**: Percentage of profitable trades
- **ROI**: Return on investment
- **Max/Min ROI**: Peak and trough performance
- **Balance in pips**: Total pip gain/loss
- **Long/Short ratio**: Trade distribution

## Model Variants

- **Default**: 12:00 → 16:30 prediction window
- **12-hour**: Extended 12-hour prediction window
- **SIDE**: Optimized for sideways/ranging markets

## Results Visualization

The simulator generates interactive Plotly charts showing:
- ROI over time for each strategy
- IWMA predictions vs actual values
- Price movements and entry/exit points

## Configuration

### Hyperparameter Tuning

Edit `HyperParameters.py` to adjust:
- Network architecture (neurons, layers)
- Learning rate and optimization
- Training/testing data split
- Prediction time windows

### Simulation Settings

Edit `SimulationParameters.py` to adjust:
- Initial trading capital
- Position sizing (volume ratio)
- Transaction costs (spread, swap)
- Risk management thresholds

## Data Format

The project expects EUR/USD minute data in CSV format:
```
Date,Open,High,Low,Close
01.01.2020 00:00:00.000,1.12150,1.12155,1.12145,1.12150
```

Files should be named: `EURUSD_1M_YYYY.csv`

## Research Background

This project is based on academic research in quantitative finance and machine learning applications to forex trading. See included documents:
- `VascoAmaral_MasterThesis.pdf` - Complete thesis documentation
- `VascoAmaral_Article.pdf` - Research paper
- `Vasco_Presentation.pptx` - Project presentation

## License

This project is for educational and research purposes.

## Disclaimer

⚠️ **Trading Risk Warning**: This software is for educational purposes only. Forex trading involves substantial risk of loss. Past performance does not guarantee future results. Do not trade with money you cannot afford to lose.

## Author

Vasco Amorim do Amaral

## Contributing

This is a research project. For questions or collaboration opportunities, please open an issue.
