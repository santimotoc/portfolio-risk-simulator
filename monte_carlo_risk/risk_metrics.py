"""
Risk Metrics Calculation Module

This module calculates various portfolio risk metrics from Monte Carlo simulation results.

Key Risk Metrics Explained:
---------------------------

1. Value at Risk (VaR):
   The maximum expected loss over a given time horizon at a specified confidence level.
   Example: "95% VaR of $10,000" means there's a 5% chance of losing more than $10,000.

   Mathematically: VaR_α = -percentile(returns, (1-α)*100)
   where α is confidence level (e.g., 0.95)

2. Conditional VaR (CVaR) / Expected Shortfall:
   The expected loss given that the loss exceeds VaR. It answers: "If things go bad,
   how bad will they be on average?"

   CVaR_α = E[Loss | Loss > VaR_α]

   CVaR is generally considered a better risk measure than VaR because:
   - It captures tail risk more completely
   - It satisfies mathematical properties of a "coherent risk measure"

3. Maximum Drawdown:
   The largest peak-to-trough decline in portfolio value. It measures the worst
   historical loss from a peak before a new peak is achieved.

   MDD = max((Peak_i - Trough_i) / Peak_i)

4. Sharpe Ratio:
   Risk-adjusted return measure. Higher is better.

   Sharpe = (E[R] - R_f) / σ(R)
   where R_f is risk-free rate (typically ~0.02 or 2%)

5. Sortino Ratio:
   Similar to Sharpe but only penalizes downside volatility.

   Sortino = (E[R] - R_f) / σ_downside(R)
"""

from typing import Optional
import numpy as np
from dataclasses import dataclass


@dataclass
class RiskMetricsResult:
    """
    Container for risk metrics calculation results.

    This dataclass stores all computed risk metrics in a structured format
    for easy access and display.

    Attributes
    ----------
    var_95 : float
        95% Value at Risk (dollar amount at risk)
    var_99 : float
        99% Value at Risk
    cvar_95 : float
        95% Conditional VaR (Expected Shortfall)
    cvar_99 : float
        99% Conditional VaR
    max_drawdown : float
        Maximum drawdown as a decimal (e.g., 0.15 = 15%)
    sharpe_ratio : float
        Annualized Sharpe ratio
    sortino_ratio : float
        Annualized Sortino ratio
    mean_return : float
        Mean total return
    volatility : float
        Standard deviation of returns
    skewness : float
        Skewness of return distribution
    kurtosis : float
        Excess kurtosis of return distribution
    prob_loss : float
        Probability of loss (final value < initial)
    """
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    mean_return: float
    volatility: float
    skewness: float
    kurtosis: float
    prob_loss: float


class RiskMetrics:
    """
    Risk Metrics Calculator

    This class computes various risk metrics from Monte Carlo simulation results.
    It provides both individual metric calculations and a comprehensive analysis.

    Parameters
    ----------
    risk_free_rate : float
        Annual risk-free rate for Sharpe/Sortino calculations (default: 0.02 = 2%)

    Example
    -------
    >>> from monte_carlo_risk import MonteCarloSimulator, RiskMetrics
    >>> simulator = MonteCarloSimulator(initial_investment=100000)
    >>> results = simulator.run_simulation()
    >>> risk_calc = RiskMetrics()
    >>> metrics = risk_calc.calculate_all_metrics(results)
    >>> print(f"95% VaR: ${metrics.var_95:,.2f}")
    """

    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate

    def calculate_var(
        self,
        final_values: np.ndarray,
        initial_investment: float,
        confidence_level: float = 0.95
    ) -> float:
        """
        Calculate Value at Risk (VaR).

        VaR represents the maximum expected loss at a given confidence level.
        It's calculated as the negative of the (1-α) percentile of returns.

        Parameters
        ----------
        final_values : np.ndarray
            Array of final portfolio values from simulation
        initial_investment : float
            Initial portfolio value
        confidence_level : float
            Confidence level (e.g., 0.95 for 95% VaR)

        Returns
        -------
        float
            VaR in dollar terms (positive number represents potential loss)

        Notes
        -----
        For 95% VaR, we look at the 5th percentile of final values.
        VaR = Initial - Percentile_5(Final_Values)

        Example
        -------
        >>> var_95 = risk_calc.calculate_var(final_values, 100000, 0.95)
        >>> print(f"95% VaR: ${var_95:,.2f}")
        """
        # Calculate the percentile corresponding to the confidence level
        # For 95% confidence, we want the 5th percentile (worst 5% of outcomes)
        percentile = (1 - confidence_level) * 100
        var_threshold = np.percentile(final_values, percentile)

        # VaR is the potential loss at this threshold
        # Positive = potential loss amount, Negative = guaranteed gain (even worst case is profitable)
        var = initial_investment - var_threshold

        return var

    def calculate_cvar(
        self,
        final_values: np.ndarray,
        initial_investment: float,
        confidence_level: float = 0.95
    ) -> float:
        """
        Calculate Conditional Value at Risk (CVaR) / Expected Shortfall.

        CVaR is the expected loss given that we're in the worst (1-α) scenarios.
        It's always >= VaR and provides a more complete picture of tail risk.

        Parameters
        ----------
        final_values : np.ndarray
            Array of final portfolio values
        initial_investment : float
            Initial portfolio value
        confidence_level : float
            Confidence level

        Returns
        -------
        float
            CVaR in dollar terms

        Notes
        -----
        CVaR = E[Loss | Loss > VaR]
        We calculate this by averaging all values below the VaR threshold.

        Example
        -------
        >>> cvar_95 = risk_calc.calculate_cvar(final_values, 100000, 0.95)
        >>> print(f"95% CVaR: ${cvar_95:,.2f}")
        """
        # Find the VaR threshold value
        percentile = (1 - confidence_level) * 100
        var_threshold = np.percentile(final_values, percentile)

        # Get all values below (worse than) the VaR threshold
        tail_values = final_values[final_values <= var_threshold]

        if len(tail_values) == 0:
            return 0.0

        # CVaR is the expected loss in the tail
        # Positive = expected loss amount, Negative = guaranteed gain (even worst cases are profitable)
        expected_tail_value = np.mean(tail_values)
        cvar = initial_investment - expected_tail_value

        return cvar

    def calculate_max_drawdown(self, portfolio_paths: np.ndarray) -> float:
        """
        Calculate Maximum Drawdown across all simulation paths.

        Maximum drawdown measures the largest peak-to-trough decline.
        It's an important metric for understanding the worst-case loss
        that could occur during the investment period.

        Parameters
        ----------
        portfolio_paths : np.ndarray
            Array of shape (num_simulations, time_steps) with portfolio values

        Returns
        -------
        float
            Maximum drawdown as a decimal (e.g., 0.25 = 25% drawdown)

        Notes
        -----
        For each path:
        1. Calculate running maximum (peak)
        2. Calculate drawdown at each point = (peak - current) / peak
        3. Find maximum drawdown for each path
        4. Return average maximum drawdown across all paths

        Example
        -------
        >>> max_dd = risk_calc.calculate_max_drawdown(portfolio_paths)
        >>> print(f"Maximum Drawdown: {max_dd*100:.1f}%")
        """
        # Calculate running maximum for each path
        # This represents the peak value seen up to each point
        running_max = np.maximum.accumulate(portfolio_paths, axis=1)

        # Calculate drawdown at each time step
        # Drawdown = (Peak - Current) / Peak
        drawdowns = (running_max - portfolio_paths) / running_max

        # Find maximum drawdown for each simulation path
        max_drawdowns_per_path = np.max(drawdowns, axis=1)

        # Return average maximum drawdown across all simulations
        return np.mean(max_drawdowns_per_path)

    def calculate_sharpe_ratio(
        self,
        final_values: np.ndarray,
        initial_investment: float,
        time_horizon_years: float
    ) -> float:
        """
        Calculate annualized Sharpe Ratio.

        The Sharpe ratio measures risk-adjusted return. It tells us how much
        excess return we get per unit of total risk (volatility).

        Parameters
        ----------
        final_values : np.ndarray
            Array of final portfolio values
        initial_investment : float
            Initial investment
        time_horizon_years : float
            Investment horizon in years

        Returns
        -------
        float
            Annualized Sharpe ratio

        Notes
        -----
        Sharpe = (Annualized_Return - Risk_Free_Rate) / Annualized_Volatility

        Interpretation:
        - < 1: Sub-optimal risk-adjusted returns
        - 1-2: Good
        - 2-3: Very good
        - > 3: Excellent

        Example
        -------
        >>> sharpe = risk_calc.calculate_sharpe_ratio(final_values, 100000, 1.0)
        >>> print(f"Sharpe Ratio: {sharpe:.2f}")
        """
        # Calculate total returns
        total_returns = (final_values - initial_investment) / initial_investment

        # Annualize returns and volatility
        # For annualization: multiply mean by 1/T, multiply std by sqrt(1/T)
        annualized_return = np.mean(total_returns) / time_horizon_years
        annualized_volatility = np.std(total_returns) / np.sqrt(time_horizon_years)

        if annualized_volatility == 0:
            return 0.0

        # Calculate Sharpe ratio
        sharpe = (annualized_return - self.risk_free_rate) / annualized_volatility

        return sharpe

    def calculate_sortino_ratio(
        self,
        final_values: np.ndarray,
        initial_investment: float,
        time_horizon_years: float
    ) -> float:
        """
        Calculate annualized Sortino Ratio.

        Similar to Sharpe ratio but only considers downside volatility.
        This is often preferred because it doesn't penalize upside volatility.

        Parameters
        ----------
        final_values : np.ndarray
            Array of final portfolio values
        initial_investment : float
            Initial investment
        time_horizon_years : float
            Investment horizon in years

        Returns
        -------
        float
            Annualized Sortino ratio

        Notes
        -----
        Sortino = (Return - Risk_Free) / Downside_Deviation
        where Downside_Deviation = sqrt(mean(min(return - target, 0)^2))

        Example
        -------
        >>> sortino = risk_calc.calculate_sortino_ratio(final_values, 100000, 1.0)
        >>> print(f"Sortino Ratio: {sortino:.2f}")
        """
        # Calculate total returns
        total_returns = (final_values - initial_investment) / initial_investment

        # Annualize return
        annualized_return = np.mean(total_returns) / time_horizon_years

        # Calculate downside deviation
        # Only consider negative excess returns (below risk-free rate)
        target_return = self.risk_free_rate * time_horizon_years
        downside_returns = np.minimum(total_returns - target_return, 0)
        downside_variance = np.mean(downside_returns ** 2)
        downside_deviation = np.sqrt(downside_variance) / np.sqrt(time_horizon_years)

        if downside_deviation == 0:
            return 0.0 if annualized_return <= self.risk_free_rate else float('inf')

        # Calculate Sortino ratio
        sortino = (annualized_return - self.risk_free_rate) / downside_deviation

        return sortino

    def calculate_all_metrics(self, simulation_results: dict) -> RiskMetricsResult:
        """
        Calculate all risk metrics from simulation results.

        This is a convenience method that computes all available risk metrics
        and returns them in a structured format.

        Parameters
        ----------
        simulation_results : dict
            Results dictionary from MonteCarloSimulator.run_simulation()

        Returns
        -------
        RiskMetricsResult
            Dataclass containing all computed metrics

        Example
        -------
        >>> metrics = risk_calc.calculate_all_metrics(results)
        >>> print(f"VaR (95%): ${metrics.var_95:,.2f}")
        >>> print(f"CVaR (95%): ${metrics.cvar_95:,.2f}")
        >>> print(f"Max Drawdown: {metrics.max_drawdown*100:.1f}%")
        >>> print(f"Sharpe Ratio: {metrics.sharpe_ratio:.2f}")
        """
        final_values = simulation_results['final_values']
        portfolio_paths = simulation_results['portfolio_paths']
        params = simulation_results['parameters']

        initial_investment = params['initial_investment']
        time_horizon = params['time_horizon_years']

        # Calculate returns for distribution statistics
        total_returns = (final_values - initial_investment) / initial_investment

        # Calculate all metrics
        metrics = RiskMetricsResult(
            var_95=self.calculate_var(final_values, initial_investment, 0.95),
            var_99=self.calculate_var(final_values, initial_investment, 0.99),
            cvar_95=self.calculate_cvar(final_values, initial_investment, 0.95),
            cvar_99=self.calculate_cvar(final_values, initial_investment, 0.99),
            max_drawdown=self.calculate_max_drawdown(portfolio_paths),
            sharpe_ratio=self.calculate_sharpe_ratio(
                final_values, initial_investment, time_horizon
            ),
            sortino_ratio=self.calculate_sortino_ratio(
                final_values, initial_investment, time_horizon
            ),
            mean_return=np.mean(total_returns),
            volatility=np.std(total_returns),
            skewness=float(self._calculate_skewness(total_returns)),
            kurtosis=float(self._calculate_kurtosis(total_returns)),
            prob_loss=np.mean(final_values < initial_investment)
        )

        return metrics

    @staticmethod
    def _calculate_skewness(returns: np.ndarray) -> float:
        """
        Calculate skewness of return distribution.

        Skewness measures asymmetry:
        - Negative skew: More extreme negative returns (left tail)
        - Positive skew: More extreme positive returns (right tail)
        - Zero skew: Symmetric distribution

        Parameters
        ----------
        returns : np.ndarray
            Array of returns

        Returns
        -------
        float
            Skewness coefficient
        """
        n = len(returns)
        mean = np.mean(returns)
        std = np.std(returns)

        if std == 0:
            return 0.0

        skew = np.sum(((returns - mean) / std) ** 3) / n
        return skew

    @staticmethod
    def _calculate_kurtosis(returns: np.ndarray) -> float:
        """
        Calculate excess kurtosis of return distribution.

        Kurtosis measures "tailedness":
        - Positive kurtosis: Heavier tails than normal (leptokurtic)
        - Negative kurtosis: Lighter tails than normal (platykurtic)
        - Zero kurtosis: Normal-like tails (mesokurtic)

        Parameters
        ----------
        returns : np.ndarray
            Array of returns

        Returns
        -------
        float
            Excess kurtosis (kurtosis - 3)
        """
        n = len(returns)
        mean = np.mean(returns)
        std = np.std(returns)

        if std == 0:
            return 0.0

        # Excess kurtosis = kurtosis - 3 (so normal distribution has 0)
        kurt = np.sum(((returns - mean) / std) ** 4) / n - 3
        return kurt

    def compare_distributions(
        self,
        results_dict: dict
    ) -> dict:
        """
        Compare risk metrics across different distributions.

        Parameters
        ----------
        results_dict : dict
            Dictionary mapping DistributionType to simulation results

        Returns
        -------
        dict
            Dictionary mapping distribution names to their RiskMetricsResult

        Example
        -------
        >>> all_results = simulator.run_all_distributions()
        >>> comparison = risk_calc.compare_distributions(all_results)
        >>> for dist_name, metrics in comparison.items():
        ...     print(f"{dist_name}: VaR = ${metrics.var_95:,.2f}")
        """
        comparison = {}

        for dist_type, results in results_dict.items():
            metrics = self.calculate_all_metrics(results)
            comparison[dist_type.value] = metrics

        return comparison
