"""
Visualization utilities for cryptocurrency analysis.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional


def plot_fear_greed_trend(fgi_df: pd.DataFrame, 
                         figsize: tuple = (14, 6),
                         save_path: Optional[str] = None) -> None:
    """
    Plot Fear & Greed Index trend over time.
    
    Parameters
    ----------
    fgi_df : pd.DataFrame
        Fear & Greed Index dataframe
    figsize : tuple
        Figure size (width, height)
    save_path : Optional[str]
        Path to save the figure
    """
    plt.figure(figsize=figsize)
    
    # Plot the trend
    plt.plot(fgi_df['date'], fgi_df['value'], linewidth=2, color='steelblue')
    
    # Add classification regions
    plt.axhline(y=25, color='red', linestyle='--', alpha=0.5, label='Fear/Extreme Fear')
    plt.axhline(y=45, color='orange', linestyle='--', alpha=0.5, label='Neutral threshold')
    plt.axhline(y=75, color='green', linestyle='--', alpha=0.5, label='Greed/Extreme Greed')
    
    plt.xlabel('Date')
    plt.ylabel('Fear & Greed Index Value')
    plt.title('Cryptocurrency Fear & Greed Index Over Time')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    plt.show()


def plot_sentiment_distribution(fgi_df: pd.DataFrame,
                               figsize: tuple = (10, 6),
                               save_path: Optional[str] = None) -> None:
    """
    Plot distribution of sentiment classifications.
    
    Parameters
    ----------
    fgi_df : pd.DataFrame
        Fear & Greed Index dataframe
    figsize : tuple
        Figure size
    save_path : Optional[str]
        Path to save the figure
    """
    plt.figure(figsize=figsize)
    
    classification_counts = fgi_df['classification'].value_counts()
    colors = {
        'Extreme Fear': '#8B0000',
        'Fear': '#FF6347',
        'Neutral': '#FFD700',
        'Greed': '#90EE90',
        'Extreme Greed': '#006400'
    }
    
    classification_counts.plot(
        kind='bar',
        color=[colors.get(x, 'steelblue') for x in classification_counts.index],
        figsize=figsize
    )
    
    plt.xlabel('Sentiment Classification')
    plt.ylabel('Number of Days')
    plt.title('Distribution of Fear & Greed Index Classifications')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    plt.show()


def create_dashboard(fgi_df: pd.DataFrame, 
                    save_path: Optional[str] = None) -> None:
    """
    Create a comprehensive dashboard with multiple visualizations.
    
    Parameters
    ----------
    fgi_df : pd.DataFrame
        Fear & Greed Index dataframe
    save_path : Optional[str]
        Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 1. Trend over time
    axes[0, 0].plot(fgi_df['date'], fgi_df['value'], linewidth=2, color='steelblue')
    axes[0, 0].set_title('FGI Trend Over Time')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Index Value')
    axes[0, 0].grid(alpha=0.3)
    
    # 2. Distribution histogram
    axes[0, 1].hist(fgi_df['value'], bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('Distribution of FGI Values')
    axes[0, 1].set_xlabel('Index Value')
    axes[0, 1].set_ylabel('Frequency')
    
    # 3. Classification pie chart
    classification_counts = fgi_df['classification'].value_counts()
    colors_map = {
        'Extreme Fear': '#8B0000',
        'Fear': '#FF6347',
        'Neutral': '#FFD700',
        'Greed': '#90EE90',
        'Extreme Greed': '#006400'
    }
    colors = [colors_map.get(x, 'steelblue') for x in classification_counts.index]
    axes[1, 0].pie(classification_counts, labels=classification_counts.index, 
                   colors=colors, autopct='%1.1f%%')
    axes[1, 0].set_title('Classification Distribution')
    
    # 4. Statistics box
    axes[1, 1].axis('off')
    stats_text = f"""
    Statistics Summary
    
    Mean Value: {fgi_df['value'].mean():.2f}
    Std Dev: {fgi_df['value'].std():.2f}
    Min: {fgi_df['value'].min():.0f}
    Max: {fgi_df['value'].max():.0f}
    
    Data Points: {len(fgi_df)}
    Date Range: {fgi_df['date'].min().date()} to {fgi_df['date'].max().date()}
    """
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                   verticalalignment='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    plt.show()


def set_style(style: str = 'darkgrid') -> None:
    """
    Set seaborn style for all visualizations.
    
    Parameters
    ----------
    style : str
        Seaborn style name
    """
    sns.set_style(style)
    sns.set_palette("husl")
