"""
Data loading and preprocessing utilities for cryptocurrency trading analysis.
"""

import pandas as pd


TRADING_NUMERIC_COLUMNS = [
    'execution_price',
    'size_tokens',
    'size_usd',
    'start_position',
    'closed_pnl',
    'fee',
    'order_id',
    'trade_id',
    'timestamp',
]


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with consistent snake_case column names."""
    result = df.copy()
    result.columns = (
        result.columns.str.strip()
        .str.lower()
        .str.replace(r'[^0-9a-zA-Z]+', '_', regex=True)
        .str.strip('_')
    )
    return result


def load_fear_greed_index(filepath: str) -> pd.DataFrame:
    """
    Load Fear & Greed Index data from CSV file.
    
    Parameters
    ----------
    filepath : str
        Path to the fear_greed_index.csv file
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: timestamp, value, classification, date
        
    Example
    -------
    >>> fgi = load_fear_greed_index('data/fear_greed_index.csv')
    >>> fgi.head()
    """
    df = pd.read_csv(filepath)
    df = _standardize_columns(df)

    required = {'value', 'classification'}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Fear & Greed data is missing required columns: {sorted(missing)}")

    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    
    # Convert timestamp to datetime if present
    if 'timestamp' in df.columns:
        numeric_timestamp = pd.to_numeric(df['timestamp'], errors='coerce')
        unit = 'ms' if numeric_timestamp.dropna().gt(10**12).any() else 's'
        df['timestamp'] = pd.to_datetime(numeric_timestamp, unit=unit, errors='coerce')
    
    # Ensure date column is datetime
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    elif 'timestamp' in df.columns:
        df['date'] = df['timestamp'].dt.normalize()
    else:
        raise ValueError("Fear & Greed data needs either a 'date' or 'timestamp' column")
    
    return df.sort_values('date').reset_index(drop=True)


def load_trading_data(filepath: str) -> pd.DataFrame:
    """
    Load historical trading data from CSV file.
    
    Parameters
    ----------
    filepath : str
        Path to the historical_data.csv file
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing trading transaction records
        
    Example
    -------
    >>> trades = load_trading_data('data/historical_data.csv')
    >>> trades.head()
    """
    df = pd.read_csv(filepath)
    return clean_trading_data(df)


def merge_trading_with_sentiment(trades_df: pd.DataFrame, 
                                 fgi_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge trading data with Fear & Greed Index data by date.
    
    Parameters
    ----------
    trades_df : pd.DataFrame
        Trading transactions dataframe
    fgi_df : pd.DataFrame
        Fear & Greed Index dataframe
        
    Returns
    -------
    pd.DataFrame
        Merged dataframe with sentiment data aligned to trading dates
    """
    trades = clean_trading_data(trades_df)
    fgi = fgi_df.copy()

    fgi = _standardize_columns(fgi)
    if 'date' not in fgi.columns:
        if 'timestamp' not in fgi.columns:
            raise ValueError("Fear & Greed data needs a 'date' or 'timestamp' column to merge")
        timestamp = fgi['timestamp']
        if pd.api.types.is_numeric_dtype(timestamp):
            unit = 'ms' if timestamp.dropna().gt(10**12).any() else 's'
            fgi['date'] = pd.to_datetime(timestamp, unit=unit, errors='coerce').dt.normalize()
        else:
            fgi['date'] = pd.to_datetime(timestamp, errors='coerce').dt.normalize()
    else:
        fgi['date'] = pd.to_datetime(fgi['date'], errors='coerce').dt.normalize()

    if 'date' not in trades.columns:
        raise ValueError("Trading data needs a timestamp column that can be converted to a date")

    sentiment_columns = ['date']
    rename_map = {}
    if 'value' in fgi.columns:
        sentiment_columns.append('value')
        rename_map['value'] = 'fgi_value'
    if 'classification' in fgi.columns:
        sentiment_columns.append('classification')
        rename_map['classification'] = 'fgi_classification'

    sentiment = fgi[sentiment_columns].dropna(subset=['date']).drop_duplicates('date')
    sentiment = sentiment.rename(columns=rename_map)
    return trades.merge(sentiment, on='date', how='left')


def clean_trading_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess trading data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw trading data
        
    Returns
    -------
    pd.DataFrame
        Cleaned trading data
    """
    df_clean = _standardize_columns(df)
    
    # Remove duplicates
    df_clean = df_clean.drop_duplicates()

    for column in TRADING_NUMERIC_COLUMNS:
        if column in df_clean.columns:
            df_clean[column] = pd.to_numeric(df_clean[column], errors='coerce')

    if 'timestamp_ist' in df_clean.columns:
        df_clean['timestamp_ist'] = pd.to_datetime(
            df_clean['timestamp_ist'],
            dayfirst=True,
            errors='coerce',
        )

    if 'timestamp' in df_clean.columns:
        numeric_timestamp = pd.to_numeric(df_clean['timestamp'], errors='coerce')
        unit = 'ms' if numeric_timestamp.dropna().gt(10**12).any() else 's'
        df_clean['timestamp_datetime'] = pd.to_datetime(
            numeric_timestamp,
            unit=unit,
            errors='coerce',
        )

    if 'timestamp_ist' in df_clean.columns:
        df_clean['date'] = df_clean['timestamp_ist'].dt.normalize()
    elif 'timestamp_datetime' in df_clean.columns:
        df_clean['date'] = df_clean['timestamp_datetime'].dt.normalize()

    sort_column = 'timestamp_ist' if 'timestamp_ist' in df_clean.columns else 'timestamp_datetime'
    if sort_column in df_clean.columns:
        df_clean = df_clean.sort_values(sort_column)

    df_clean = df_clean.reset_index(drop=True)
    return df_clean


def get_summary_statistics(df: pd.DataFrame) -> dict:
    """
    Get summary statistics for a dataframe.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
        
    Returns
    -------
    dict
        Dictionary with summary statistics
    """
    return {
        'total_records': len(df),
        'columns': df.columns.tolist(),
        'missing_values': df.isnull().sum().to_dict(),
        'numeric_summary': df.describe().to_dict()
    }
