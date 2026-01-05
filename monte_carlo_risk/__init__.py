"""
Monte Carlo Portfolio Risk Simulator

A Python package for simulating portfolio returns and calculating risk metrics
using Monte Carlo methods with various probability distributions.

This package is designed for educational purposes to demonstrate:
- Monte Carlo simulation techniques
- Risk metrics calculation (VaR, CVaR, Sharpe ratio, etc.)
- The impact of different probability distributions on risk assessment

Author: University Portfolio Project
"""

from .simulation import MonteCarloSimulator, DistributionType
from .risk_metrics import RiskMetrics
from .visualization import RiskVisualizer
from .data_fetcher import StockDataFetcher, fetch_and_calculate_metrics

__version__ = "1.0.0"
__all__ = [
    "MonteCarloSimulator",
    "DistributionType",
    "RiskMetrics",
    "RiskVisualizer",
    "StockDataFetcher",
    "fetch_and_calculate_metrics",
]
