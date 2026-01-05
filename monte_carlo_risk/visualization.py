"""
Visualization Module

This module provides visualization tools for Monte Carlo simulation results.
It creates informative charts to help understand portfolio risk characteristics.

Visualizations included:
- Distribution histograms of final portfolio values
- VaR cutoff visualization
- Sample portfolio paths over time
- Risk metrics comparison tables
"""

from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd

from .simulation import DistributionType
from .risk_metrics import RiskMetrics, RiskMetricsResult


class RiskVisualizer:
    """
    Visualization tools for Monte Carlo simulation results.

    This class provides methods to create various charts and tables
    that help understand and communicate portfolio risk.

    Parameters
    ----------
    figsize : tuple
        Default figure size for plots (width, height)
    style : str
        Matplotlib style to use

    Example
    -------
    >>> visualizer = RiskVisualizer()
    >>> visualizer.plot_final_value_distribution(results)
    >>> plt.show()
    """

    def __init__(self, figsize: tuple = (10, 6), style: str = 'seaborn-v0_8-whitegrid'):
        self.figsize = figsize
        try:
            plt.style.use(style)
        except OSError:
            # Fallback if style not available
            plt.style.use('seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default')

    def plot_final_value_distribution(
        self,
        simulation_results: dict,
        bins: int = 50,
        show_stats: bool = True,
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot histogram of final portfolio values.

        This visualization shows the distribution of possible outcomes,
        helping to understand the range and likelihood of different results.

        Parameters
        ----------
        simulation_results : dict
            Results from MonteCarloSimulator.run_simulation()
        bins : int
            Number of histogram bins
        show_stats : bool
            Whether to display statistics on the plot
        ax : Optional[plt.Axes]
            Axes to plot on (creates new figure if None)

        Returns
        -------
        plt.Axes
            The axes object with the plot

        Example
        -------
        >>> ax = visualizer.plot_final_value_distribution(results)
        >>> plt.savefig('distribution.png')
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)

        final_values = simulation_results['final_values']
        params = simulation_results['parameters']
        dist_name = simulation_results['distribution'].value

        # Create histogram
        valid_values = final_values[np.isfinite(final_values)]

        if len(valid_values) == 0:
            ax.text(0.5, 0.5, 'No finite values to plot', 
                    ha='center', va='center', transform=ax.transAxes)
            return

        ax.hist(valid_values, bins=bins, edgecolor='black', alpha=0.7,
                color='steelblue', density=True)

        # Add vertical lines for key statistics
        initial = params['initial_investment']
        mean_val = np.mean(final_values)
        median_val = np.median(final_values)

        ax.axvline(initial, color='red', linestyle='--', linewidth=2,
                   label=f'Initial: ${initial:,.0f}')
        ax.axvline(mean_val, color='green', linestyle='-', linewidth=2,
                   label=f'Mean: ${mean_val:,.0f}')
        ax.axvline(median_val, color='orange', linestyle='-.', linewidth=2,
                   label=f'Median: ${median_val:,.0f}')

        # Labels and title
        ax.set_xlabel('Final Portfolio Value ($)', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'Distribution of Final Portfolio Values\n({dist_name.title()} Distribution)',
                     fontsize=14)
        ax.legend(loc='upper right')

        # Add statistics text box
        if show_stats:
            std_val = np.std(final_values)
            prob_loss = np.mean(final_values < initial)
            stats_text = (f'Std Dev: ${std_val:,.0f}\n'
                         f'P(Loss): {prob_loss:.1%}')
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                   verticalalignment='top', fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        return ax

    def plot_var_visualization(
        self,
        simulation_results: dict,
        confidence_level: float = 0.95,
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Visualize Value at Risk with histogram and cutoff line.

        This plot shows the VaR threshold and highlights the tail of the
        distribution that represents the worst-case scenarios.

        Parameters
        ----------
        simulation_results : dict
            Results from MonteCarloSimulator.run_simulation()
        confidence_level : float
            Confidence level for VaR (e.g., 0.95)
        ax : Optional[plt.Axes]
            Axes to plot on

        Returns
        -------
        plt.Axes
            The axes object with the plot

        Example
        -------
        >>> visualizer.plot_var_visualization(results, confidence_level=0.95)
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)

        final_values = simulation_results['final_values']
        params = simulation_results['parameters']
        initial = params['initial_investment']

        # Calculate VaR threshold
        percentile = (1 - confidence_level) * 100
        var_threshold = np.percentile(final_values, percentile)
        var_amount = initial - var_threshold

        # Create histogram with two colors
        bins = 50
        n, bin_edges, patches = ax.hist(final_values, bins=bins, edgecolor='black', alpha=0.7)

        # Color the tail (losses beyond VaR) differently
        for patch, left_edge in zip(patches, bin_edges[:-1]):
            if left_edge < var_threshold:
                patch.set_facecolor('red')
                patch.set_alpha(0.8)
            else:
                patch.set_facecolor('steelblue')
                patch.set_alpha(0.7)

        # Add VaR line
        ax.axvline(var_threshold, color='darkred', linestyle='--', linewidth=2,
                   label=f'{confidence_level:.0%} VaR: ${var_amount:,.0f}')

        # Add initial value line
        ax.axvline(initial, color='green', linestyle='-', linewidth=2,
                   label=f'Initial: ${initial:,.0f}')

        # Labels
        ax.set_xlabel('Final Portfolio Value ($)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f'Value at Risk Visualization ({confidence_level:.0%} Confidence)',
                     fontsize=14)
        ax.legend(loc='upper right')

        # Add annotation
        ax.annotate(f'{(1-confidence_level)*100:.0f}% of outcomes\nin this tail',
                   xy=(var_threshold * 0.95, ax.get_ylim()[1] * 0.3),
                   fontsize=10, color='darkred',
                   bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.8))

        return ax

    def plot_portfolio_paths(
        self,
        simulation_results: dict,
        num_paths: int = 100,
        show_percentiles: bool = True,
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot sample portfolio value paths over time.

        This visualization shows how portfolio values evolve, with optional
        percentile bands to show the range of outcomes.

        Parameters
        ----------
        simulation_results : dict
            Results from MonteCarloSimulator.run_simulation()
        num_paths : int
            Number of sample paths to display
        show_percentiles : bool
            Whether to show percentile bands
        ax : Optional[plt.Axes]
            Axes to plot on

        Returns
        -------
        plt.Axes
            The axes object with the plot

        Example
        -------
        >>> visualizer.plot_portfolio_paths(results, num_paths=50)
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)

        portfolio_paths = simulation_results['portfolio_paths']
        time_points = simulation_results['time_points']
        params = simulation_results['parameters']

        # Select random sample of paths to plot
        num_sims = portfolio_paths.shape[0]
        sample_indices = np.random.choice(num_sims, min(num_paths, num_sims), replace=False)

        # Plot sample paths with low alpha
        for idx in sample_indices:
            ax.plot(time_points, portfolio_paths[idx, :], alpha=0.1, color='steelblue', linewidth=0.5)

        # Add percentile bands if requested
        if show_percentiles:
            percentiles = [5, 25, 50, 75, 95]
            percentile_values = np.percentile(portfolio_paths, percentiles, axis=0)

            # Fill between percentile bands
            ax.fill_between(time_points, percentile_values[0], percentile_values[4],
                           alpha=0.2, color='blue', label='5th-95th percentile')
            ax.fill_between(time_points, percentile_values[1], percentile_values[3],
                           alpha=0.3, color='blue', label='25th-75th percentile')

            # Plot median
            ax.plot(time_points, percentile_values[2], color='darkblue', linewidth=2,
                   label='Median')

        # Add initial value line
        ax.axhline(params['initial_investment'], color='red', linestyle='--',
                   linewidth=1.5, label='Initial Investment')

        # Labels
        ax.set_xlabel('Time (Years)', fontsize=12)
        ax.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax.set_title('Simulated Portfolio Paths Over Time', fontsize=14)
        ax.legend(loc='upper left')

        # Format y-axis with dollar signs
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        return ax

    def plot_distribution_comparison(
        self,
        results_dict: dict,
        bins: int = 50,
        figsize: Optional[tuple] = None
    ) -> Figure:
        """
        Compare final value distributions across different distribution types.

        Creates a subplot for each distribution to facilitate visual comparison.

        Parameters
        ----------
        results_dict : dict
            Dictionary mapping DistributionType to simulation results
        bins : int
            Number of histogram bins
        figsize : Optional[tuple]
            Figure size (uses default if None)

        Returns
        -------
        Figure
            The matplotlib figure object

        Example
        -------
        >>> all_results = simulator.run_all_distributions()
        >>> fig = visualizer.plot_distribution_comparison(all_results)
        >>> fig.savefig('comparison.png')
        """
        num_dists = len(results_dict)
        fig_size = figsize or (12, 4 * num_dists)
        fig, axes = plt.subplots(num_dists, 1, figsize=fig_size)

        if num_dists == 1:
            axes = [axes]

        for ax, (dist_type, results) in zip(axes, results_dict.items()):
            self.plot_final_value_distribution(results, bins=bins, ax=ax)

        plt.tight_layout()
        return fig

    def create_metrics_comparison_table(
        self,
        results_dict: dict,
        risk_free_rate: float = 0.02
    ) -> pd.DataFrame:
        """
        Create a comparison table of risk metrics across distributions.

        This generates a formatted DataFrame that can be displayed or exported.

        Parameters
        ----------
        results_dict : dict
            Dictionary mapping DistributionType to simulation results
        risk_free_rate : float
            Risk-free rate for Sharpe/Sortino calculations

        Returns
        -------
        pd.DataFrame
            Table with risk metrics for each distribution

        Example
        -------
        >>> table = visualizer.create_metrics_comparison_table(all_results)
        >>> print(table.to_string())
        """
        risk_calc = RiskMetrics(risk_free_rate=risk_free_rate)
        data = []

        for dist_type, results in results_dict.items():
            metrics = risk_calc.calculate_all_metrics(results)
            params = results['parameters']

            row = {
                'Distribution': dist_type.value.title(),
                'Mean Return': f'{metrics.mean_return:.2%}',
                'Volatility': f'{metrics.volatility:.2%}',
                'VaR (95%)': f'${metrics.var_95:,.0f}',
                'CVaR (95%)': f'${metrics.cvar_95:,.0f}',
                'Max Drawdown': f'{metrics.max_drawdown:.2%}',
                'Sharpe Ratio': f'{metrics.sharpe_ratio:.2f}',
                'Sortino Ratio': f'{metrics.sortino_ratio:.2f}',
                'P(Loss)': f'{metrics.prob_loss:.1%}',
                'Skewness': f'{metrics.skewness:.2f}',
                'Kurtosis': f'{metrics.kurtosis:.2f}'
            }
            data.append(row)

        df = pd.DataFrame(data)
        return df

    def plot_complete_analysis(
        self,
        results_dict: dict,
        figsize: tuple = (16, 12)
    ) -> Figure:
        """
        Create a comprehensive visualization dashboard.

        This creates a multi-panel figure with:
        - Distribution histograms for each distribution type
        - VaR visualization
        - Portfolio paths
        - Metrics comparison table

        Parameters
        ----------
        results_dict : dict
            Dictionary mapping DistributionType to simulation results
        figsize : tuple
            Figure size

        Returns
        -------
        Figure
            The matplotlib figure object

        Example
        -------
        >>> all_results = simulator.run_all_distributions()
        >>> fig = visualizer.plot_complete_analysis(all_results)
        >>> fig.savefig('complete_analysis.png', dpi=150)
        """
        # Create figure with grid layout
        fig = plt.figure(figsize=figsize)

        # Define grid
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Plot histograms for each distribution (top row)
        dist_list = list(results_dict.items())
        for i, (dist_type, results) in enumerate(dist_list):
            ax = fig.add_subplot(gs[0, i])
            self.plot_final_value_distribution(results, ax=ax, show_stats=False)
            ax.set_title(f'{dist_type.value.title()} Distribution', fontsize=11)

        # VaR visualization for Normal distribution (middle left)
        if DistributionType.NORMAL in results_dict:
            ax_var = fig.add_subplot(gs[1, 0])
            self.plot_var_visualization(results_dict[DistributionType.NORMAL], ax=ax_var)
            ax_var.set_title('VaR Visualization (Normal)', fontsize=11)

        # Portfolio paths for Normal distribution (middle center and right)
        if DistributionType.NORMAL in results_dict:
            ax_paths = fig.add_subplot(gs[1, 1:])
            self.plot_portfolio_paths(results_dict[DistributionType.NORMAL], ax=ax_paths)
            ax_paths.set_title('Portfolio Paths (Normal Distribution)', fontsize=11)

        # Metrics table (bottom)
        ax_table = fig.add_subplot(gs[2, :])
        ax_table.axis('off')

        # Create and display table
        table_df = self.create_metrics_comparison_table(results_dict)

        # Create table
        table = ax_table.table(
            cellText=table_df.values,
            colLabels=table_df.columns,
            cellLoc='center',
            loc='center',
            colColours=['lightsteelblue'] * len(table_df.columns)
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.2, 1.5)

        ax_table.set_title('Risk Metrics Comparison', fontsize=12, pad=20)

        plt.suptitle('Monte Carlo Portfolio Risk Analysis', fontsize=16, y=1.02)

        return fig

    def plot_drawdown_analysis(
        self,
        simulation_results: dict,
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot drawdown distribution and timeline.

        Parameters
        ----------
        simulation_results : dict
            Results from MonteCarloSimulator.run_simulation()
        ax : Optional[plt.Axes]
            Axes to plot on

        Returns
        -------
        plt.Axes
            The axes object with the plot
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)

        portfolio_paths = simulation_results['portfolio_paths']
        time_points = simulation_results['time_points']

        # Calculate drawdowns
        running_max = np.maximum.accumulate(portfolio_paths, axis=1)
        drawdowns = (running_max - portfolio_paths) / running_max

        # Calculate percentiles of drawdowns over time
        dd_percentiles = np.percentile(drawdowns, [25, 50, 75, 95], axis=0)

        # Plot
        ax.fill_between(time_points, 0, dd_percentiles[3] * 100,
                       alpha=0.3, color='red', label='95th percentile')
        ax.fill_between(time_points, 0, dd_percentiles[2] * 100,
                       alpha=0.4, color='orange', label='75th percentile')
        ax.plot(time_points, dd_percentiles[1] * 100, color='darkred',
               linewidth=2, label='Median')

        ax.set_xlabel('Time (Years)', fontsize=12)
        ax.set_ylabel('Drawdown (%)', fontsize=12)
        ax.set_title('Drawdown Analysis Over Time', fontsize=14)
        ax.legend(loc='upper right')
        ax.invert_yaxis()  # Drawdowns are shown as positive going down

        return ax
