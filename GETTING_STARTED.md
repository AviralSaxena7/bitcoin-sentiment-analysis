# Getting Started with Your Internship Project

## What This Project Does

This project loads cryptocurrency trading data, aligns it with the Fear & Greed Index by date, and calculates basic performance and sentiment-correlation metrics.

## Step 1: Check Your Data Files

Place these CSV files in the `data/` folder:

- `fear_greed_index.csv`
- `historical_data.csv`

Expected structure:

```text
Internship Assignment/
data/
  fear_greed_index.csv
  historical_data.csv
notebooks/
  01_exploratory_analysis.ipynb
src/
  analysis.py
  data_loader.py
  visualizations.py
tests/
  test_analysis.py
```

## Step 2: Use the Virtual Environment

From the project directory:

```powershell
.\.venv\Scripts\Activate.ps1
```

If dependencies are missing, install them:

```powershell
pip install -r requirements.txt
```

## Step 3: Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Step 4: Run a Quick Analysis

```python
from src.data_loader import load_fear_greed_index, load_trading_data, merge_trading_with_sentiment
from src.analysis import analyze_trading_performance, correlate_sentiment_with_performance

fgi = load_fear_greed_index("data/fear_greed_index.csv")
trades = load_trading_data("data/historical_data.csv")
merged = merge_trading_with_sentiment(trades, fgi)

print(analyze_trading_performance(trades))
print(correlate_sentiment_with_performance(trades, fgi))
print(merged.head())
```

## Step 5: Use the Notebook

```powershell
.\.venv\Scripts\jupyter.exe notebook notebooks/01_exploratory_analysis.ipynb
```

## Troubleshooting

If you see `ModuleNotFoundError`, make sure you are using the `.venv` interpreter and have installed `requirements.txt`.

If a merge returns empty sentiment values, check that trade dates and Fear & Greed dates overlap.
