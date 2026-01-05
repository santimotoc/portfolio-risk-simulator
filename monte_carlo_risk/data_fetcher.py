"""
Stock Data Fetcher Module

This module provides functionality to fetch historical stock data from Yahoo Finance
and calculate annualized returns and volatility for use in Monte Carlo simulations.

Usage:
    from monte_carlo_risk.data_fetcher import StockDataFetcher

    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data("AAPL", "2020-01-01", "2023-12-31")
    metrics = fetcher.calculate_metrics(data)
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional
import yfinance as yf


class StockDataFetcher:
    """
    Fetches historical stock data and calculates financial metrics.

    This class uses Yahoo Finance to retrieve stock price data and
    computes annualized returns and volatility for use in simulations.
    """

    # Common exchanges and their typical tickers
    EXCHANGES = {
        'NASDAQ': 'NASDAQ',
        'NYSE': 'NYSE',
        'BOTH': 'NASDAQ/NYSE'
    }

    # Trading days per year (US markets)
    TRADING_DAYS_PER_YEAR = 252

    def __init__(self):
        """Initialize the StockDataFetcher."""
        pass

    def fetch_stock_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        exchange: str = 'BOTH'
    ) -> pd.DataFrame:
        """
        Fetch historical stock data from Yahoo Finance.

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            exchange: Stock exchange ('NASDAQ', 'NYSE', or 'BOTH')

        Returns:
            DataFrame with historical price data

        Raises:
            ValueError: If ticker is invalid or no data is found
        """
        # Validate dates
        try:
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            if start_dt >= end_dt:
                raise ValueError("Start date must be before end date")
        except ValueError as e:
            if "does not match format" in str(e):
                raise ValueError("Dates must be in 'YYYY-MM-DD' format")
            raise

        # Fetch data from Yahoo Finance
        print(f"Fetching data for {ticker} from {start_date} to {end_date}...")

        try:
            stock = yf.Ticker(ticker)
            data = stock.history(start=start_date, end=end_date)

            if data.empty:
                raise ValueError(
                    f"No data found for ticker '{ticker}'. "
                    "Please verify the ticker symbol is correct."
                )

            # Get stock info to verify exchange if specified
            if exchange != 'BOTH':
                info = stock.info
                stock_exchange = info.get('exchange', '').upper()

                # Map common exchange names
                exchange_map = {
                    'NMS': 'NASDAQ',
                    'NGM': 'NASDAQ',
                    'NCM': 'NASDAQ',
                    'NYQ': 'NYSE',
                    'NYS': 'NYSE',
                }

                mapped_exchange = exchange_map.get(stock_exchange, stock_exchange)

                if exchange.upper() not in mapped_exchange and mapped_exchange not in exchange.upper():
                    print(f"  Warning: {ticker} is listed on {mapped_exchange}, not {exchange}")

            print(f"  Retrieved {len(data)} trading days of data")

            return data

        except Exception as e:
            if "No data found" in str(e):
                raise ValueError(
                    f"No data found for ticker '{ticker}'. "
                    "Please verify the ticker symbol is correct."
                )
            raise

    def calculate_metrics(self, data: pd.DataFrame) -> dict:
        """
        Calculate annualized return and volatility from historical data.

        Args:
            data: DataFrame with historical price data (must have 'Close' column)

        Returns:
            Dictionary containing:
                - expected_annual_return: Annualized mean return
                - annual_volatility: Annualized standard deviation
                - daily_returns: Series of daily returns
                - total_return: Total return over the period
                - num_trading_days: Number of trading days in the data
        """
        if 'Close' not in data.columns:
            raise ValueError("Data must contain 'Close' column")

        # Calculate daily returns using log returns
        # Log returns are preferred for financial analysis because they're
        # time-additive and more normally distributed
        prices = data['Close']
        daily_returns = np.log(prices / prices.shift(1)).dropna()

        # Calculate annualized metrics
        mean_daily_return = daily_returns.mean()
        daily_volatility = daily_returns.std()

        # Annualize the metrics
        # For log returns: annual_return = daily_return * trading_days
        # For volatility: annual_vol = daily_vol * sqrt(trading_days)
        expected_annual_return = mean_daily_return * self.TRADING_DAYS_PER_YEAR
        annual_volatility = daily_volatility * np.sqrt(self.TRADING_DAYS_PER_YEAR)

        # Calculate total return over the period
        total_return = (prices.iloc[-1] / prices.iloc[0]) - 1

        return {
            'expected_annual_return': expected_annual_return,
            'annual_volatility': annual_volatility,
            'daily_returns': daily_returns,
            'total_return': total_return,
            'num_trading_days': len(daily_returns),
            'start_price': prices.iloc[0],
            'end_price': prices.iloc[-1],
            'mean_daily_return': mean_daily_return,
            'daily_volatility': daily_volatility,
        }

    def get_stock_info(self, ticker: str) -> dict:
        """
        Get basic information about a stock.

        Args:
            ticker: Stock ticker symbol

        Returns:
            Dictionary with stock information
        """
        stock = yf.Ticker(ticker)
        info = stock.info

        return {
            'name': info.get('longName', info.get('shortName', ticker)),
            'exchange': info.get('exchange', 'Unknown'),
            'currency': info.get('currency', 'USD'),
            'sector': info.get('sector', 'Unknown'),
            'industry': info.get('industry', 'Unknown'),
        }

    def validate_ticker(self, ticker: str) -> bool:
        """
        Validate that a ticker symbol exists and has data.

        Args:
            ticker: Stock ticker symbol to validate

        Returns:
            True if ticker is valid, False otherwise
        """
        try:
            stock = yf.Ticker(ticker)
            # Try to get recent data
            data = stock.history(period='5d')
            return not data.empty
        except Exception:
            return False


def fetch_and_calculate_metrics(
    ticker: str,
    start_date: str,
    end_date: str,
    exchange: str = 'BOTH'
) -> dict:
    """
    Convenience function to fetch stock data and calculate metrics in one call.

    Args:
        ticker: Stock ticker symbol
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        exchange: Stock exchange ('NASDAQ', 'NYSE', or 'BOTH')

    Returns:
        Dictionary containing stock metrics and data
    """
    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data(ticker, start_date, end_date, exchange)
    metrics = fetcher.calculate_metrics(data)

    try:
        info = fetcher.get_stock_info(ticker)
        metrics['stock_info'] = info
    except Exception:
        metrics['stock_info'] = {'name': ticker}

    return metrics
