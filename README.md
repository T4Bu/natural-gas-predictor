# GasPredict

A machine learning application that predicts natural gas futures prices using Random Forest and Support Vector Regression (SVR), trained on historical market data from Yahoo Finance.

## Setup

Requires Python 3.9+

```bash
cd natural-gas-predictor
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

## Usage

```bash
python natural_gas_predictor.py
```

The app will:
- Download historical natural gas futures data from Yahoo Finance
- Train Random Forest and SVR models on 28 engineered features
- Print evaluation metrics (MAE, RMSE, R²) and a 5-day price prediction
- Save 6 charts to the `output/` folder
