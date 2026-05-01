"""
Analysis functions for cryptocurrency trading and sentiment data.
"""

import pandas as pd
import numpy as np
from typing import Dict

from .data_loader import merge_trading_with_sentiment, clean_trading_data


def _numeric_column(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype='float64')
    return pd.to_numeric(df[column], errors='coerce').fillna(default)


def analyze_fear_greed_distribution(fgi_df: pd.DataFrame) -> Dict:
    """
    Analyze the distribution of Fear & Greed Index values over time.
    
    Parameters
    ----------
    fgi_df : pd.DataFrame
        Fear & Greed Index dataframe
        
    Returns
    -------
    Dict
        Statistics including mean, std, distribution by classification
    """
    if 'value' not in fgi_df.columns:
        raise ValueError("Fear & Greed data must include a 'value' column")

    values = pd.to_numeric(fgi_df['value'], errors='coerce')
    classifications = (
        fgi_df['classification']
        if 'classification' in fgi_df.columns
        else values.apply(categorize_sentiment)
    )

    analysis = {
        'mean_value': values.mean(),
        'std_value': values.std(),
        'min_value': values.min(),
        'max_value': values.max(),
        'classification_counts': classifications.value_counts().to_dict(),
    }
    
    return analysis


def categorize_sentiment(value: int) -> str:
    """
    Categorize a Fear & Greed Index value.
    
    Parameters
    ----------
    value : int
        Fear & Greed Index value (0-100)
        
    Returns
    -------
    str
        Category name
    """
    if pd.isna(value):
        return 'Unknown'

    if value < 25:
        return 'Extreme Fear'
    elif value < 45:
        return 'Fear'
    elif value < 55:
        return 'Neutral'
    elif value < 75:
        return 'Greed'
    else:
        return 'Extreme Greed'


def analyze_trading_performance(trades_df: pd.DataFrame) -> Dict:
    """
    Analyze overall trading performance metrics.
    
    Parameters
    ----------
    trades_df : pd.DataFrame
        Trading transactions dataframe
        
    Returns
    -------
    Dict
        Performance metrics including PnL, fees, volume, and win rate
    """
    trades = clean_trading_data(trades_df)
    pnl = _numeric_column(trades, 'closed_pnl')
    fees = _numeric_column(trades, 'fee')
    volume = _numeric_column(trades, 'size_usd')
    closed_trades = trades[pnl != 0]

    analysis = {
        'total_trades': len(trades),
        'closed_trades': len(closed_trades),
        'total_volume_usd': float(volume.sum()),
        'gross_pnl': float(pnl.sum()),
        'total_fees': float(fees.sum()),
        'net_pnl': float((pnl - fees).sum()),
        'average_pnl': float(pnl.mean()) if len(pnl) else 0.0,
        'win_rate': float((closed_trades['closed_pnl'] > 0).mean()) if len(closed_trades) else 0.0,
        'largest_win': float(pnl.max()) if len(pnl) else 0.0,
        'largest_loss': float(pnl.min()) if len(pnl) else 0.0,
    }

    if 'coin' in trades.columns:
        analysis['pnl_by_coin'] = pnl.groupby(trades['coin']).sum().sort_values(ascending=False).to_dict()

    if 'direction' in trades.columns:
        analysis['pnl_by_direction'] = pnl.groupby(trades['direction']).sum().to_dict()

    return analysis


def correlate_sentiment_with_performance(trades_df: pd.DataFrame, 
                                         fgi_df: pd.DataFrame) -> Dict:
    """
    Correlate trading performance with sentiment conditions.
    
    Parameters
    ----------
    trades_df : pd.DataFrame
        Trading transactions
    fgi_df : pd.DataFrame
        Fear & Greed Index data
        
    Returns
    -------
    Dict
        Correlation analysis results
    """
    merged = merge_trading_with_sentiment(trades_df, fgi_df)

    required = {'closed_pnl', 'fgi_value', 'fgi_classification'}
    missing = required.difference(merged.columns)
    if missing:
        raise ValueError(f"Merged data is missing required columns: {sorted(missing)}")

    valid = merged.dropna(subset=['closed_pnl', 'fgi_value'])
    correlation = (
        valid['closed_pnl'].corr(valid['fgi_value'])
        if len(valid) > 1 and valid['fgi_value'].nunique() > 1
        else np.nan
    )

    grouped = (
        merged.dropna(subset=['fgi_classification'])
        .groupby('fgi_classification')
        .agg(
            trade_count=('closed_pnl', 'size'),
            gross_pnl=('closed_pnl', 'sum'),
            average_pnl=('closed_pnl', 'mean'),
            total_volume_usd=('size_usd', 'sum') if 'size_usd' in merged.columns else ('closed_pnl', 'size'),
        )
        .to_dict(orient='index')
    )

    return {
        'sentiment_pnl_correlation': correlation,
        'performance_by_sentiment': grouped,
        'matched_trades': int(merged['fgi_value'].notna().sum()),
        'unmatched_trades': int(merged['fgi_value'].isna().sum()),
    }


def calculate_returns(trades_df: pd.DataFrame) -> pd.Series:
    """
    Calculate returns from trading data.
    
    Parameters
    ----------
    trades_df : pd.DataFrame
        Trading transactions
        
    Returns
    -------
    pd.Series
        Return values calculated as closed PnL divided by absolute USD size
    """
    trades = clean_trading_data(trades_df)
    if 'closed_pnl' not in trades.columns:
        raise ValueError("Trading data must include a 'closed_pnl' column")

    pnl = trades['closed_pnl'].fillna(0)
    if 'size_usd' not in trades.columns:
        return pnl

    capital = trades['size_usd'].replace(0, np.nan).abs()
    returns = pnl / capital
    return returns.replace([np.inf, -np.inf], np.nan).fillna(0)


def get_sentiment_periods(fgi_df: pd.DataFrame) -> Dict[str, Dict]:
    """
    Identify continuous periods of each sentiment level.
    
    Parameters
    ----------
    fgi_df : pd.DataFrame
        Fear & Greed Index data
        
    Returns
    -------
    Dict[str, Dict]
        Counts, percentages, and continuous periods for each classification
    """
    if not {'date', 'classification'}.issubset(fgi_df.columns):
        raise ValueError("Fear & Greed data must include 'date' and 'classification' columns")

    df = fgi_df.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date', 'classification']).sort_values('date').reset_index(drop=True)
    periods = {}

    for classification, group in df.groupby('classification'):
        streak_id = (group['date'].diff().dt.days.ne(1)).cumsum()
        streaks = []
        for _, streak in group.groupby(streak_id):
            streaks.append({
                'start_date': streak['date'].min(),
                'end_date': streak['date'].max(),
                'days': int(len(streak)),
            })

        periods[classification] = {
            'count': int(len(group)),
            'percentage': float((len(group) / len(df)) * 100) if len(df) else 0.0,
            'periods': streaks,
        }

    return periods
