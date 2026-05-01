"""
Unit tests for analysis module.
"""

import unittest
import pandas as pd
from src.analysis import (
    analyze_fear_greed_distribution,
    analyze_trading_performance,
    calculate_returns,
    categorize_sentiment,
    correlate_sentiment_with_performance,
    get_sentiment_periods,
)
from src.data_loader import clean_trading_data, merge_trading_with_sentiment


class TestAnalysis(unittest.TestCase):
    """Test cases for analysis functions."""
    
    def test_categorize_sentiment(self):
        """Test sentiment categorization."""
        self.assertEqual(categorize_sentiment(10), 'Extreme Fear')
        self.assertEqual(categorize_sentiment(30), 'Fear')
        self.assertEqual(categorize_sentiment(50), 'Neutral')
        self.assertEqual(categorize_sentiment(60), 'Greed')
        self.assertEqual(categorize_sentiment(80), 'Extreme Greed')
        self.assertEqual(categorize_sentiment(float('nan')), 'Unknown')
    
    def test_analyze_fear_greed_distribution(self):
        """Test fear & greed distribution analysis."""
        # Create sample data
        df = pd.DataFrame({
            'value': [10, 30, 50, 60, 80],
            'classification': ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
        })
        
        result = analyze_fear_greed_distribution(df)
        
        self.assertEqual(result['mean_value'], 46.0)
        self.assertEqual(result['min_value'], 10)
        self.assertEqual(result['max_value'], 80)
        self.assertIn('classification_counts', result)

    def test_clean_trading_data_standardizes_columns(self):
        """Test trading data cleaning and date creation."""
        df = pd.DataFrame({
            'Execution Price': ['100.5'],
            'Size USD': ['10'],
            'Closed PnL': ['2.5'],
            'Fee': ['0.1'],
            'Timestamp IST': ['02-12-2024 22:50'],
        })

        result = clean_trading_data(df)

        self.assertIn('execution_price', result.columns)
        self.assertIn('date', result.columns)
        self.assertEqual(result.loc[0, 'closed_pnl'], 2.5)

    def test_merge_trading_with_sentiment(self):
        """Test date-based sentiment merge."""
        trades = pd.DataFrame({
            'Closed PnL': [10],
            'Size USD': [100],
            'Timestamp IST': ['02-12-2024 22:50'],
        })
        fgi = pd.DataFrame({
            'date': ['2024-12-02'],
            'value': [72],
            'classification': ['Greed'],
        })

        result = merge_trading_with_sentiment(trades, fgi)

        self.assertEqual(result.loc[0, 'fgi_value'], 72)
        self.assertEqual(result.loc[0, 'fgi_classification'], 'Greed')

    def test_analyze_trading_performance(self):
        """Test trading performance metrics."""
        trades = pd.DataFrame({
            'Closed PnL': [10, -4, 0],
            'Size USD': [100, 80, 20],
            'Fee': [1, 1, 0.5],
            'Coin': ['BTC', 'BTC', 'ETH'],
            'Direction': ['Long', 'Long', 'Short'],
        })

        result = analyze_trading_performance(trades)

        self.assertEqual(result['total_trades'], 3)
        self.assertEqual(result['closed_trades'], 2)
        self.assertEqual(result['gross_pnl'], 6.0)
        self.assertEqual(result['net_pnl'], 3.5)
        self.assertEqual(result['win_rate'], 0.5)

    def test_calculate_returns(self):
        """Test return calculation from PnL and trade size."""
        trades = pd.DataFrame({
            'Closed PnL': [10, -5, 5],
            'Size USD': [100, 50, 0],
        })

        result = calculate_returns(trades)

        self.assertEqual(result.tolist(), [0.1, -0.1, 0.0])

    def test_correlate_sentiment_with_performance(self):
        """Test sentiment and PnL correlation output."""
        trades = pd.DataFrame({
            'Closed PnL': [10, -5],
            'Size USD': [100, 100],
            'Timestamp IST': ['01-01-2024 10:00', '02-01-2024 10:00'],
        })
        fgi = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02'],
            'value': [80, 20],
            'classification': ['Extreme Greed', 'Extreme Fear'],
        })

        result = correlate_sentiment_with_performance(trades, fgi)

        self.assertEqual(result['matched_trades'], 2)
        self.assertIn('Extreme Greed', result['performance_by_sentiment'])

    def test_get_sentiment_periods(self):
        """Test continuous sentiment period detection."""
        fgi = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02', '2024-01-04'],
            'classification': ['Fear', 'Fear', 'Fear'],
        })

        result = get_sentiment_periods(fgi)

        self.assertEqual(result['Fear']['count'], 3)
        self.assertEqual(len(result['Fear']['periods']), 2)


if __name__ == '__main__':
    unittest.main()
