"""
Monte Carlo Simulation Module

This module implements the core Monte Carlo simulation logic for portfolio returns.
It supports multiple probability distributions to model different market conditions.

Key Concepts:
-------------
- Monte Carlo simulation: A computational technique that uses random sampling to obtain
  numerical results. For portfolio simulation, we generate thousands of possible future
  scenarios based on assumed return distributions.

- Geometric Brownian Motion (GBM): The standard model for stock price dynamics, where
  returns follow a log-normal distribution. The price evolves as:
  dS = μS*dt + σS*dW
  where μ is drift (expected return), σ is volatility, and dW is a Wiener process.

- Distribution choices affect tail risk estimation:
  * Normal: Assumes returns are normally distributed (may underestimate tail risk)
  * Student-t: Has heavier tails, better captures extreme events
"""

from enum import Enum
from typing import Optional
import numpy as np
from scipy import stats


class DistributionType(Enum):
    """
    Enumeration of supported probability distributions for return modeling.

    Each distribution has different characteristics that affect risk estimation:
    - NORMAL: Bell-shaped, 68-95-99.7 rule applies, may underestimate extremes
    - STUDENT_T: Similar to normal but with heavier tails, df parameter controls tail weight
    """
    NORMAL = "normal"
    STUDENT_T = "student_t"


class MonteCarloSimulator:
    """
    Monte Carlo Portfolio Simulator

    This class generates simulated portfolio value paths using Monte Carlo methods.
    It supports multiple probability distributions to model return behavior.

    The simulation uses a discrete-time approximation of Geometric Brownian Motion,
    where each time step's return is drawn from the specified distribution.

    Parameters
    ----------
    initial_investment : float
        Starting portfolio value in currency units
    expected_annual_return : float
        Expected annualized return (e.g., 0.08 for 8%)
    annual_volatility : float
        Annualized volatility/standard deviation (e.g., 0.15 for 15%)
    time_horizon_years : float
        Investment horizon in years
    num_simulations : int
        Number of Monte Carlo paths to generate (more = better accuracy)
    time_steps_per_year : int
        Number of discrete time steps per year (e.g., 252 for daily)
    random_seed : Optional[int]
        Seed for reproducibility

    Attributes
    ----------
    simulation_results : dict
        Dictionary containing simulation results for each distribution type

    Example
    -------
    >>> simulator = MonteCarloSimulator(
    ...     initial_investment=100000,
    ...     expected_annual_return=0.08,
    ...     annual_volatility=0.15,
    ...     time_horizon_years=1,
    ...     num_simulations=10000
    ... )
    >>> results = simulator.run_simulation(DistributionType.NORMAL)
    """

    def __init__(
        self,
        initial_investment: float = 100000.0,
        expected_annual_return: float = 0.08,
        annual_volatility: float = 0.15,
        time_horizon_years: float = 1.0,
        num_simulations: int = 10000,
        time_steps_per_year: int = 252,
        random_seed: Optional[int] = None
    ):
        # Validate inputs
        if initial_investment <= 0:
            raise ValueError("Initial investment must be positive")
        if annual_volatility < 0:
            raise ValueError("Volatility cannot be negative")
        if time_horizon_years <= 0:
            raise ValueError("Time horizon must be positive")
        if num_simulations < 1:
            raise ValueError("Must run at least one simulation")
        if time_steps_per_year < 1:
            raise ValueError("Must have at least one time step per year")

        self.initial_investment = initial_investment
        self.expected_annual_return = expected_annual_return
        self.annual_volatility = annual_volatility
        self.time_horizon_years = time_horizon_years
        self.num_simulations = num_simulations
        self.time_steps_per_year = time_steps_per_year

        # Calculate derived parameters
        self.total_time_steps = int(time_horizon_years * time_steps_per_year)
        self.dt = 1.0 / time_steps_per_year  # Time increment in years

        # Per-step parameters (converting annual to per-step)
        # For GBM: μ_step = μ_annual * dt, σ_step = σ_annual * sqrt(dt)
        self.step_drift = expected_annual_return * self.dt
        self.step_volatility = annual_volatility * np.sqrt(self.dt)

        # Set random seed for reproducibility
        if random_seed is not None:
            np.random.seed(random_seed)

        # Storage for results
        self.simulation_results: dict = {}

    def _generate_random_returns(
        self,
        distribution: DistributionType,
        degrees_of_freedom: int = 5
    ) -> np.ndarray:
        """
        Generate random returns from the specified distribution.

        This function draws random samples and scales them to have the correct
        mean (drift) and standard deviation (volatility) for each time step.

        Parameters
        ----------
        distribution : DistributionType
            The probability distribution to use
        degrees_of_freedom : int
            Degrees of freedom for Student-t distribution (lower = heavier tails)

        Returns
        -------
        np.ndarray
            Array of shape (num_simulations, total_time_steps) containing returns

        Notes
        -----
        For Student-t: We scale by sqrt((df-2)/df) to achieve target variance.
        """
        shape = (self.num_simulations, self.total_time_steps)

        if distribution == DistributionType.NORMAL:
            # Standard normal → scale to target mean and std
            # Returns follow: r = μ*dt + σ*sqrt(dt)*Z where Z ~ N(0,1)
            z = np.random.standard_normal(shape)
            returns = self.step_drift + self.step_volatility * z

        elif distribution == DistributionType.STUDENT_T:
            # Student-t has variance = df/(df-2) for df > 2
            # We scale to achieve target volatility
            if degrees_of_freedom <= 2:
                raise ValueError("Degrees of freedom must be > 2 for finite variance")

            # Generate standard t-distributed samples
            t_samples = stats.t.rvs(df=degrees_of_freedom, size=shape)

            # Scale factor to achieve unit variance
            scale_factor = np.sqrt((degrees_of_freedom - 2) / degrees_of_freedom)

            # Transform to target mean and volatility
            returns = self.step_drift + self.step_volatility * scale_factor * t_samples

        else:
            raise ValueError(f"Unsupported distribution: {distribution}")

        return returns

    def run_simulation(
        self,
        distribution: DistributionType = DistributionType.NORMAL,
        degrees_of_freedom: int = 5
    ) -> dict:
        """
        Run Monte Carlo simulation for the specified distribution.

        This method generates multiple portfolio value paths by:
        1. Drawing random returns from the specified distribution
        2. Converting returns to price multipliers: exp(return)
        3. Computing cumulative product to get portfolio value paths

        The use of exp(return) assumes log-returns, which ensures prices
        stay positive and compounds correctly over time.

        Parameters
        ----------
        distribution : DistributionType
            Probability distribution for returns
        degrees_of_freedom : int
            For Student-t distribution only

        Returns
        -------
        dict
            Dictionary containing:
            - 'portfolio_paths': Array of shape (num_simulations, total_time_steps + 1)
            - 'final_values': Array of final portfolio values
            - 'returns': Array of period returns
            - 'time_points': Array of time points in years
            - 'distribution': The distribution used

        Example
        -------
        >>> results = simulator.run_simulation(DistributionType.STUDENT_T, df=5)
        >>> final_values = results['final_values']
        >>> print(f"Mean final value: ${final_values.mean():,.2f}")
        """
        # Generate random returns
        returns = self._generate_random_returns(distribution, degrees_of_freedom)

        # Convert to multiplicative factors using exponential
        # If r is log-return, then price_new = price_old * exp(r)
        price_multipliers = np.exp(returns)

        # Initialize portfolio paths array
        # Shape: (num_simulations, total_time_steps + 1) to include initial value
        portfolio_paths = np.zeros((self.num_simulations, self.total_time_steps + 1))
        portfolio_paths[:, 0] = self.initial_investment

        # Compute cumulative portfolio values
        # Each column is the portfolio value at that time step
        cumulative_product = np.cumprod(price_multipliers, axis=1)
        portfolio_paths[:, 1:] = self.initial_investment * cumulative_product

        # Extract final values
        final_values = portfolio_paths[:, -1]

        # Create time points array
        time_points = np.linspace(0, self.time_horizon_years, self.total_time_steps + 1)

        # Store results
        results = {
            'portfolio_paths': portfolio_paths,
            'final_values': final_values,
            'returns': returns,
            'time_points': time_points,
            'distribution': distribution,
            'parameters': {
                'initial_investment': self.initial_investment,
                'expected_annual_return': self.expected_annual_return,
                'annual_volatility': self.annual_volatility,
                'time_horizon_years': self.time_horizon_years,
                'num_simulations': self.num_simulations,
                'degrees_of_freedom': degrees_of_freedom if distribution == DistributionType.STUDENT_T else None
            }
        }

        # Cache results by distribution type
        self.simulation_results[distribution] = results

        return results

    def run_all_distributions(self, degrees_of_freedom: int = 5) -> dict:
        """
        Run simulations for all supported distributions.

        This is a convenience method to compare results across different
        distributional assumptions.

        Parameters
        ----------
        degrees_of_freedom : int
            Degrees of freedom for Student-t distribution

        Returns
        -------
        dict
            Dictionary mapping DistributionType to simulation results

        Example
        -------
        >>> all_results = simulator.run_all_distributions()
        >>> for dist, results in all_results.items():
        ...     print(f"{dist.value}: Mean = ${results['final_values'].mean():,.2f}")
        """
        all_results = {}

        for dist in DistributionType:
            results = self.run_simulation(dist, degrees_of_freedom)
            all_results[dist] = results

        return all_results

    def get_summary_statistics(self, results: dict) -> dict:
        """
        Calculate summary statistics for simulation results.

        Parameters
        ----------
        results : dict
            Results dictionary from run_simulation()

        Returns
        -------
        dict
            Dictionary of summary statistics including:
            - mean, median, std of final values
            - min, max, percentiles
            - total return statistics
        """
        final_values = results['final_values']

        # Calculate total returns
        total_returns = (final_values - self.initial_investment) / self.initial_investment

        summary = {
            'mean_final_value': np.mean(final_values),
            'median_final_value': np.median(final_values),
            'std_final_value': np.std(final_values),
            'min_final_value': np.min(final_values),
            'max_final_value': np.max(final_values),
            'percentile_5': np.percentile(final_values, 5),
            'percentile_25': np.percentile(final_values, 25),
            'percentile_75': np.percentile(final_values, 75),
            'percentile_95': np.percentile(final_values, 95),
            'mean_total_return': np.mean(total_returns),
            'median_total_return': np.median(total_returns),
            'std_total_return': np.std(total_returns),
            'prob_loss': np.mean(final_values < self.initial_investment),
            'prob_gain_10pct': np.mean(total_returns > 0.10),
        }

        return summary


def create_multi_asset_simulator(
    initial_investment: float,
    asset_weights: list[float],
    expected_returns: list[float],
    volatilities: list[float],
    correlation_matrix: np.ndarray,
    time_horizon_years: float = 1.0,
    num_simulations: int = 10000,
    random_seed: Optional[int] = None
) -> MonteCarloSimulator:
    """
    Create a simulator for a multi-asset portfolio.

    This function combines multiple assets into a single portfolio using
    modern portfolio theory. The portfolio's expected return and volatility
    are calculated from the weighted combination of assets.

    Parameters
    ----------
    initial_investment : float
        Total initial investment
    asset_weights : list[float]
        Weight of each asset (must sum to 1.0)
    expected_returns : list[float]
        Expected annual return for each asset
    volatilities : list[float]
        Annual volatility for each asset
    correlation_matrix : np.ndarray
        Correlation matrix between assets
    time_horizon_years : float
        Investment horizon
    num_simulations : int
        Number of simulation paths
    random_seed : Optional[int]
        For reproducibility

    Returns
    -------
    MonteCarloSimulator
        Configured simulator for the combined portfolio

    Notes
    -----
    Portfolio return: r_p = Σ(w_i * r_i)
    Portfolio variance: σ_p² = Σ_i Σ_j (w_i * w_j * σ_i * σ_j * ρ_ij)

    Example
    -------
    >>> weights = [0.6, 0.4]  # 60% stocks, 40% bonds
    >>> returns = [0.10, 0.04]  # 10% and 4% expected returns
    >>> vols = [0.18, 0.06]  # 18% and 6% volatility
    >>> corr = np.array([[1.0, 0.2], [0.2, 1.0]])
    >>> simulator = create_multi_asset_simulator(
    ...     100000, weights, returns, vols, corr
    ... )
    """
    weights = np.array(asset_weights)
    returns = np.array(expected_returns)
    vols = np.array(volatilities)

    # Validate inputs
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Asset weights must sum to 1.0")
    if len(weights) != len(returns) or len(weights) != len(vols):
        raise ValueError("All asset arrays must have same length")
    if correlation_matrix.shape != (len(weights), len(weights)):
        raise ValueError("Correlation matrix dimensions must match number of assets")

    # Calculate portfolio expected return (weighted average)
    portfolio_return = np.dot(weights, returns)

    # Calculate portfolio volatility using correlation matrix
    # σ_p² = w' * Σ * w where Σ is covariance matrix
    # Covariance matrix = diag(σ) * correlation * diag(σ)
    cov_matrix = np.outer(vols, vols) * correlation_matrix
    portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
    portfolio_volatility = np.sqrt(portfolio_variance)

    # Create and return simulator
    return MonteCarloSimulator(
        initial_investment=initial_investment,
        expected_annual_return=portfolio_return,
        annual_volatility=portfolio_volatility,
        time_horizon_years=time_horizon_years,
        num_simulations=num_simulations,
        random_seed=random_seed
    )
