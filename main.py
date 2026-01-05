#!/usr/bin/env python3
"""
Monte Carlo Portfolio Risk Simulator - Main Entry Point

This script demonstrates the complete workflow of the Monte Carlo risk simulator.
It can be run directly or imported to use individual components.

Usage:
    python main.py

This will:
1. Create a portfolio simulation with default parameters
2. Run Monte Carlo simulations for Normal and Student-t distributions
3. Calculate risk metrics for each distribution
4. Generate visualizations comparing the results
5. Save outputs to the 'outputs' directory
"""

import os
import numpy as np

from monte_carlo_risk import (
    MonteCarloSimulator,
    DistributionType,
    RiskMetrics,
    RiskVisualizer,
    StockDataFetcher
)
from monte_carlo_risk.simulation import create_multi_asset_simulator


def run_single_asset_analysis():
    """
    Run a complete Monte Carlo analysis for a single-asset portfolio.

    This function demonstrates the basic workflow of the simulator.
    """
    print("=" * 60)
    print("MONTE CARLO PORTFOLIO RISK SIMULATOR")
    print("=" * 60)
    print()

    # -------------------------------------------------------------------------
    # Step 1: Configure the simulation parameters
    # -------------------------------------------------------------------------
    print("Step 1: Configuring simulation parameters...")

    # Get user input
    initial_investment_input = input("Please enter your initial investment amount (e.g., 100000 or 100_000): ")
    expected_return_input = input("Please enter your expected annual return as a percentage (e.g., 8 or 8%): ")
    volatility_input = input("Please enter your annual volatility as a percentage (e.g., 18 or 18%): ")
    time_horizon_input = input("Please enter your investment timeframe in years (e.g., 1 or 5): ")
    num_simulations_input = input("Please enter the number of simulations to run (e.g., 10000): ")

    # Parse user input
    # Remove underscores and convert to float for initial investment
    initial_investment = float(initial_investment_input.replace('_', '').replace(',', ''))

    # Parse percentage inputs (handle both "8%" and "8" formats)
    expected_annual_return = float(expected_return_input.replace('%', '').strip()) / 100
    annual_volatility = float(volatility_input.replace('%', '').strip()) / 100

    # Parse numeric inputs
    time_horizon_years = float(time_horizon_input.strip())
    num_simulations = int(num_simulations_input.replace('_', '').replace(',', '').strip())

    print()

    # These parameters can be adjusted based on your analysis needs:
    # - initial_investment: Starting capital
    # - expected_annual_return: Historical average or target return
    # - annual_volatility: Standard deviation of returns (historical or implied)
    # - time_horizon_years: Investment period
    # - num_simulations: More simulations = more accurate estimates (but slower)

    simulator = MonteCarloSimulator(
        initial_investment=initial_investment,
        expected_annual_return=expected_annual_return,
        annual_volatility=annual_volatility,
        time_horizon_years=time_horizon_years,
        num_simulations=num_simulations,
        time_steps_per_year=252,         # Daily time steps (trading days)
        random_seed=42                   # For reproducibility
    )

    print(f"  Initial Investment: ${simulator.initial_investment:,.0f}")
    print(f"  Expected Return: {simulator.expected_annual_return:.1%}")
    print(f"  Annual Volatility: {simulator.annual_volatility:.1%}")
    print(f"  Time Horizon: {simulator.time_horizon_years} year(s)")
    print(f"  Number of Simulations: {simulator.num_simulations:,}")
    print()

    # -------------------------------------------------------------------------
    # Step 2: Run simulations for all distributions
    # -------------------------------------------------------------------------
    print("Step 2: Running Monte Carlo simulations...")

    all_results = simulator.run_all_distributions(degrees_of_freedom=5)

    for dist_type in DistributionType:
        results = all_results[dist_type]
        final_values = results['final_values']
        print(f"  {dist_type.value.title():12} - Mean: ${np.mean(final_values):>10,.0f}, "
              f"Median: ${np.median(final_values):>10,.0f}, "
              f"Std: ${np.std(final_values):>9,.0f}")
    print()

    # -------------------------------------------------------------------------
    # Step 3: Calculate risk metrics
    # -------------------------------------------------------------------------
    print("Step 3: Calculating risk metrics...")

    risk_calc = RiskMetrics(risk_free_rate=0.02)

    for dist_type, results in all_results.items():
        metrics = risk_calc.calculate_all_metrics(results)
        print(f"\n  {dist_type.value.upper()} DISTRIBUTION:")
        print(f"    VaR (95%):      ${metrics.var_95:>10,.0f}")
        print(f"    CVaR (95%):     ${metrics.cvar_95:>10,.0f}")
        print(f"    Max Drawdown:   {metrics.max_drawdown:>10.1%}")
        print(f"    Sharpe Ratio:   {metrics.sharpe_ratio:>10.2f}")
        print(f"    Sortino Ratio:  {metrics.sortino_ratio:>10.2f}")
        print(f"    P(Loss):        {metrics.prob_loss:>10.1%}")

    print()
    print("  Note: VaR/CVaR show potential loss. Negative values indicate")
    print("        guaranteed gains even in worst-case scenarios.")
    print()

    # -------------------------------------------------------------------------
    # Step 4: Generate visualizations
    # -------------------------------------------------------------------------
    print("Step 4: Generating visualizations...")

    # Create output directory
    output_dir = 'outputs'
    os.makedirs(output_dir, exist_ok=True)

    visualizer = RiskVisualizer()

    # Generate complete analysis dashboard
    fig = visualizer.plot_complete_analysis(all_results)
    fig.savefig(f'{output_dir}/complete_analysis.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_dir}/complete_analysis.png")

    # Generate metrics comparison table
    table = visualizer.create_metrics_comparison_table(all_results)
    table.to_csv(f'{output_dir}/risk_metrics_comparison.csv', index=False)
    print(f"  Saved: {output_dir}/risk_metrics_comparison.csv")

    print()
    print("=" * 60)
    print("Analysis complete!")
    print("=" * 60)

    return all_results


def run_multi_asset_analysis():
    """
    Demonstrate multi-asset portfolio analysis.

    This example shows a classic 60/40 stock/bond portfolio.
    """
    print("\n" + "=" * 60)
    print("MULTI-ASSET PORTFOLIO ANALYSIS")
    print("=" * 60)
    print()

    # Define a 60/40 stock/bond portfolio
    weights = [0.6, 0.4]
    expected_returns = [0.10, 0.04]  # 10% stocks, 4% bonds
    volatilities = [0.18, 0.06]      # 18% stocks, 6% bonds

    # Correlation matrix (stocks and bonds are weakly correlated)
    correlation = np.array([
        [1.0, 0.2],
        [0.2, 1.0]
    ])

    print("Portfolio Composition:")
    print(f"  Stocks: {weights[0]:.0%} (Expected: {expected_returns[0]:.1%}, Vol: {volatilities[0]:.1%})")
    print(f"  Bonds:  {weights[1]:.0%} (Expected: {expected_returns[1]:.1%}, Vol: {volatilities[1]:.1%})")
    print(f"  Stock-Bond Correlation: {correlation[0,1]:.1f}")
    print()

    # Create multi-asset simulator
    simulator = create_multi_asset_simulator(
        initial_investment=100_000,
        asset_weights=weights,
        expected_returns=expected_returns,
        volatilities=volatilities,
        correlation_matrix=correlation,
        time_horizon_years=5,
        num_simulations=10_000,
        random_seed=42
    )

    # The combined portfolio parameters are calculated automatically
    print("Combined Portfolio Parameters:")
    print(f"  Expected Return: {simulator.expected_annual_return:.2%}")
    print(f"  Portfolio Volatility: {simulator.annual_volatility:.2%}")
    print()

    # Run simulation and calculate metrics
    results = simulator.run_simulation(DistributionType.NORMAL)
    risk_calc = RiskMetrics(risk_free_rate=0.02)
    metrics = risk_calc.calculate_all_metrics(results)

    print("Risk Metrics:")
    print(f"  Mean Final Value: ${np.mean(results['final_values']):,.0f}")
    print(f"  VaR (95%):        ${metrics.var_95:,.0f}")
    print(f"  CVaR (95%):       ${metrics.cvar_95:,.0f}")
    print(f"  Sharpe Ratio:     {metrics.sharpe_ratio:.2f}")
    print()
    print("  Note: VaR/CVaR show potential loss. Negative = guaranteed gain.")
    print()

    return results


def demonstrate_distribution_differences():
    """
    Demonstrate the impact of different distributions on risk estimation.

    This example shows why distribution choice matters for risk management.
    """
    print("\n" + "=" * 60)
    print("DISTRIBUTION COMPARISON ANALYSIS")
    print("=" * 60)
    print()

    simulator = MonteCarloSimulator(
        initial_investment=100_000,
        expected_annual_return=0.08,
        annual_volatility=0.20,  # Higher volatility to show differences
        time_horizon_years=1.0,
        num_simulations=10_000,
        random_seed=42
    )

    all_results = simulator.run_all_distributions(degrees_of_freedom=5)
    risk_calc = RiskMetrics()

    print("Impact of Distribution Choice on Risk Metrics:")
    print("-" * 55)
    print(f"{'Metric':<20} {'Normal':>10} {'Student-t':>10}")
    print("-" * 55)

    metrics = {}
    for dist_type in DistributionType:
        metrics[dist_type] = risk_calc.calculate_all_metrics(all_results[dist_type])

    # Compare key metrics
    print(f"{'VaR (95%)':<20} "
          f"${metrics[DistributionType.NORMAL].var_95:>9,.0f} "
          f"${metrics[DistributionType.STUDENT_T].var_95:>9,.0f} ")

    print(f"{'CVaR (95%)':<20} "
          f"${metrics[DistributionType.NORMAL].cvar_95:>9,.0f} "
          f"${metrics[DistributionType.STUDENT_T].cvar_95:>9,.0f} ")

    print(f"{'Max Drawdown':<20} "
          f"{metrics[DistributionType.NORMAL].max_drawdown:>10.1%} "
          f"{metrics[DistributionType.STUDENT_T].max_drawdown:>10.1%} ")

    print(f"{'Kurtosis':<20} "
          f"{metrics[DistributionType.NORMAL].kurtosis:>10.2f} "
          f"{metrics[DistributionType.STUDENT_T].kurtosis:>10.2f} ")

    print("-" * 55)
    print()
    print("Key Insights:")
    print("- Normal distribution typically underestimates tail risk")
    print("- Student-t captures fat tails better (kurtosis > 0)")
    print("- Distribution choice can significantly affect risk estimates")
    print()


def run_historical_stock_analysis():
    """
    Run Monte Carlo analysis using historical stock data.

    This function allows users to:
    1. Choose a stock exchange (NASDAQ/NYSE)
    2. Enter a ticker symbol
    3. Specify a date range
    4. Automatically calculate returns and volatility from historical data
    5. Run simulations based on the calculated parameters
    """
    print("\n" + "=" * 60)
    print("HISTORICAL STOCK DATA ANALYSIS")
    print("=" * 60)
    print()

    # -------------------------------------------------------------------------
    # Step 1: Get user input for stock selection
    # -------------------------------------------------------------------------
    print("Step 1: Select stock and date range")
    print()

    # Exchange selection
    print("Available exchanges:")
    print("  1. NASDAQ")
    print("  2. NYSE")
    print("  3. Both (search all)")
    print()

    exchange_input = input("Select exchange (1/2/3): ").strip()
    exchange_map = {'1': 'NASDAQ', '2': 'NYSE', '3': 'BOTH'}
    exchange = exchange_map.get(exchange_input, 'BOTH')
    print(f"  Selected: {exchange}")
    print()

    # Ticker input
    ticker = input("Enter stock ticker symbol (e.g., AAPL, MSFT, GOOGL): ").strip().upper()
    print()

    # Date range input
    print("Enter date range for historical data:")
    start_date = input("  Start date (YYYY-MM-DD): ").strip()
    end_date = input("  End date (YYYY-MM-DD): ").strip()
    print()

    # Simulation parameters
    initial_investment_input = input("Enter initial investment amount (e.g., 100000): ").strip()
    initial_investment = float(initial_investment_input.replace('_', '').replace(',', ''))

    time_horizon_input = input("Enter investment time horizon in years (e.g., 1): ").strip()
    time_horizon_years = float(time_horizon_input)

    num_simulations_input = input("Enter number of simulations (e.g., 10000): ").strip()
    num_simulations = int(num_simulations_input.replace('_', '').replace(',', ''))
    print()

    # -------------------------------------------------------------------------
    # Step 2: Fetch historical data and calculate metrics
    # -------------------------------------------------------------------------
    print("Step 2: Fetching historical data and calculating metrics...")
    print()

    try:
        fetcher = StockDataFetcher()
        data = fetcher.fetch_stock_data(ticker, start_date, end_date, exchange)
        metrics = fetcher.calculate_metrics(data)

        # Get stock info
        try:
            stock_info = fetcher.get_stock_info(ticker)
            stock_name = stock_info.get('name', ticker)
        except Exception:
            stock_name = ticker

        print()
        print(f"Stock: {stock_name} ({ticker})")
        print(f"Data Period: {start_date} to {end_date}")
        print(f"Trading Days Analyzed: {metrics['num_trading_days']}")
        print()
        print("Calculated Parameters from Historical Data:")
        print(f"  Start Price:            ${metrics['start_price']:.2f}")
        print(f"  End Price:              ${metrics['end_price']:.2f}")
        print(f"  Total Return:           {metrics['total_return']:.2%}")
        print(f"  Expected Annual Return: {metrics['expected_annual_return']:.2%}")
        print(f"  Annual Volatility:      {metrics['annual_volatility']:.2%}")
        print()

    except ValueError as e:
        print(f"Error: {e}")
        return None

    # -------------------------------------------------------------------------
    # Step 3: Run Monte Carlo simulation
    # -------------------------------------------------------------------------
    print("Step 3: Running Monte Carlo simulation...")
    print()

    simulator = MonteCarloSimulator(
        initial_investment=initial_investment,
        expected_annual_return=metrics['expected_annual_return'],
        annual_volatility=metrics['annual_volatility'],
        time_horizon_years=time_horizon_years,
        num_simulations=num_simulations,
        time_steps_per_year=252,
        random_seed=42
    )

    print(f"Simulation Parameters:")
    print(f"  Initial Investment: ${simulator.initial_investment:,.0f}")
    print(f"  Expected Return: {simulator.expected_annual_return:.2%} (from historical data)")
    print(f"  Annual Volatility: {simulator.annual_volatility:.2%} (from historical data)")
    print(f"  Time Horizon: {simulator.time_horizon_years} year(s)")
    print(f"  Number of Simulations: {simulator.num_simulations:,}")
    print()

    # Run simulations for both distributions
    all_results = simulator.run_all_distributions(degrees_of_freedom=5)

    for dist_type in DistributionType:
        results = all_results[dist_type]
        final_values = results['final_values']
        print(f"  {dist_type.value.title():12} - Mean: ${np.mean(final_values):>10,.0f}, "
              f"Median: ${np.median(final_values):>10,.0f}, "
              f"Std: ${np.std(final_values):>9,.0f}")
    print()

    # -------------------------------------------------------------------------
    # Step 4: Calculate and display risk metrics
    # -------------------------------------------------------------------------
    print("Step 4: Calculating risk metrics...")

    risk_calc = RiskMetrics(risk_free_rate=0.02)

    for dist_type, results in all_results.items():
        risk_metrics = risk_calc.calculate_all_metrics(results)
        print(f"\n  {dist_type.value.upper()} DISTRIBUTION:")
        print(f"    VaR (95%):      ${risk_metrics.var_95:>10,.0f}")
        print(f"    CVaR (95%):     ${risk_metrics.cvar_95:>10,.0f}")
        print(f"    Max Drawdown:   {risk_metrics.max_drawdown:>10.1%}")
        print(f"    Sharpe Ratio:   {risk_metrics.sharpe_ratio:>10.2f}")
        print(f"    Sortino Ratio:  {risk_metrics.sortino_ratio:>10.2f}")
        print(f"    P(Loss):        {risk_metrics.prob_loss:>10.1%}")

    print()
    print("  Note: VaR/CVaR show potential loss. Negative values indicate")
    print("        guaranteed gains even in worst-case scenarios.")
    print()

    # -------------------------------------------------------------------------
    # Step 5: Generate visualizations
    # -------------------------------------------------------------------------
    print("Step 5: Generating visualizations...")

    output_dir = 'outputs'
    os.makedirs(output_dir, exist_ok=True)

    visualizer = RiskVisualizer()

    # Generate complete analysis dashboard
    fig = visualizer.plot_complete_analysis(all_results)
    output_file = f'{output_dir}/{ticker}_analysis.png'
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_file}")

    # Generate metrics comparison table
    table = visualizer.create_metrics_comparison_table(all_results)
    csv_file = f'{output_dir}/{ticker}_risk_metrics.csv'
    table.to_csv(csv_file, index=False)
    print(f"  Saved: {csv_file}")

    print()
    print("=" * 60)
    print(f"Analysis complete for {ticker}!")
    print("=" * 60)

    return all_results


if __name__ == "__main__":
    # Let user choose which analysis to run
    print("=" * 60)
    print("MONTE CARLO PORTFOLIO RISK SIMULATOR")
    print("=" * 60)
    print()
    print("Select analysis type:")
    print("  1. Single Asset Analysis (manual parameter input)")
    print("  2. Historical Stock Analysis (fetch real stock data)")
    print("  3. Multi-Asset Portfolio Analysis (60/40 demo)")
    print("  4. Distribution Comparison Analysis")
    print("  5. Run all analyses")
    print()

    choice = input("Enter choice (1-5): ").strip()

    if choice == '1':
        run_single_asset_analysis()
    elif choice == '2':
        run_historical_stock_analysis()
    elif choice == '3':
        run_multi_asset_analysis()
    elif choice == '4':
        demonstrate_distribution_differences()
    elif choice == '5':
        run_single_asset_analysis()
        run_historical_stock_analysis()
        run_multi_asset_analysis()
        demonstrate_distribution_differences()
    else:
        print("Invalid choice. Running historical stock analysis by default.")
        run_historical_stock_analysis()
