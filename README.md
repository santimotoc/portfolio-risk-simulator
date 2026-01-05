# Monte Carlo Portfolio Risk Simulator

A Python-based portfolio risk analysis tool that uses Monte Carlo simulation methods to estimate portfolio risk under different probability distributions. This project is designed for educational purposes to demonstrate financial risk analysis using probability theory.

## Table of Contents

- [Overview](#overview)
- [Methodology](#methodology)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Features](#features)
- [Risk Metrics Explained](#risk-metrics-explained)
- [Understanding the Distributions](#understanding-the-distributions)
- [Key Findings](#key-findings)
- [API Reference](#api-reference)
- [Example Usage](#example-usage)

## Overview

This simulator generates thousands of possible portfolio value scenarios using Monte Carlo methods, allowing you to:

- Estimate the probability distribution of future portfolio values
- Calculate risk metrics like VaR, CVaR, and Maximum Drawdown
- Compare how different return distributions affect risk estimates
- Visualize potential outcomes and risk thresholds

The project demonstrates key concepts from probability theory and financial risk management, including:
- Geometric Brownian Motion for price dynamics
- Heavy-tailed distributions for modeling extreme events
- Coherent risk measures (CVaR vs VaR)

## Methodology

### Monte Carlo Simulation

The simulator uses **Monte Carlo methods** to generate random scenarios for portfolio returns. Instead of trying to predict a single outcome, we simulate thousands of possible paths that the portfolio could take based on assumed statistical properties.

#### Mathematical Framework

Portfolio values are modeled using a discrete-time approximation of **Geometric Brownian Motion (GBM)**:

```
S(t+Δt) = S(t) × exp(r_t)
```

where:
- `S(t)` is the portfolio value at time t
- `r_t` is the log-return for period t
- `r_t ~ Distribution(μΔt, σ√Δt)`

The log-return at each time step is drawn from one of two distributions:
- Normal distribution
- Student-t distribution

### Why Different Distributions?

Real financial returns often exhibit:
- **Fat tails**: Extreme events occur more frequently than a normal distribution predicts
- **Negative skewness**: Large losses are more common than large gains
- **Excess kurtosis**: Returns are more peaked and have heavier tails

By comparing different distributions, we can understand how tail assumptions affect risk estimates.

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd monte-carlo
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Run the Demo

```bash
python main.py
```

This will run a complete analysis including:
- Single-asset portfolio simulation
- Multi-asset portfolio demonstration
- Distribution comparison analysis

Output files will be saved to the `outputs/` directory.

### Basic Python Usage

```python
from monte_carlo_risk import MonteCarloSimulator, RiskMetrics, RiskVisualizer

# Create simulator
simulator = MonteCarloSimulator(
    initial_investment=100_000,
    expected_annual_return=0.08,
    annual_volatility=0.15,
    time_horizon_years=1.0,
    num_simulations=10_000
)

# Run simulation
results = simulator.run_all_distributions()

# Calculate risk metrics
risk_calc = RiskMetrics()
for dist, result in results.items():
    metrics = risk_calc.calculate_all_metrics(result)
    print(f"{dist.value}: VaR (95%) = ${metrics.var_95:,.0f}")

# Generate visualizations
visualizer = RiskVisualizer()
fig = visualizer.plot_complete_analysis(results)
fig.savefig('analysis.png')
```

## Project Structure

```
monte-carlo/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── main.py                      # Main entry point and examples
├── monte_carlo_risk/            # Core package
│   ├── __init__.py             # Package initialization
│   ├── simulation.py           # Monte Carlo simulation engine
│   ├── risk_metrics.py         # Risk calculations (VaR, CVaR, etc.)
│   └── visualization.py        # Plotting and visualization tools
├── notebooks/                   # Jupyter notebooks
│   └── example_usage.ipynb     # Interactive tutorial
└── outputs/                     # Generated charts and tables
```

## Features

### Simulation Capabilities

- **Flexible Parameters**: Configure investment amount, returns, volatility, and horizon
- **Multiple Distributions**: Normal and Student-t (with configurable degrees of freedom)
- **Multi-Asset Portfolios**: Combine assets with different return/risk profiles
- **High Performance**: Vectorized NumPy operations for fast simulation

### Risk Metrics

| Metric | Description |
|--------|-------------|
| VaR (95%/99%) | Maximum expected loss at confidence level |
| CVaR | Expected loss in worst scenarios |
| Max Drawdown | Largest peak-to-trough decline |
| Sharpe Ratio | Risk-adjusted return (excess return / volatility) |
| Sortino Ratio | Risk-adjusted return (only downside risk) |
| Skewness | Asymmetry of return distribution |
| Kurtosis | Tail heaviness (fat tails) |

### Visualizations

- Distribution histograms of final portfolio values
- VaR cutoff visualization with tail highlighting
- Portfolio paths over time with percentile bands
- Risk metrics comparison tables
- Drawdown analysis charts

## Risk Metrics Explained

### Value at Risk (VaR)

**What it measures**: The maximum expected loss over a time horizon at a given confidence level.

**Example**: "95% VaR of $10,000" means there is a 5% probability of losing more than $10,000.

**Calculation**:
```
VaR_α = Initial Investment - Percentile(Final Values, (1-α)×100)
```

**Limitations**: VaR doesn't tell us *how much* we could lose in the worst cases—only the threshold.

### Conditional VaR (CVaR) / Expected Shortfall

**What it measures**: The expected loss given that we're in the worst (1-α)% scenarios.

**Why it's better than VaR**:
- Captures the severity of tail losses
- Is a "coherent risk measure" (satisfies mathematical properties)
- Better for portfolio optimization

**Calculation**:
```
CVaR_α = E[Loss | Loss > VaR_α]
```

### Maximum Drawdown

**What it measures**: The largest peak-to-trough decline during the investment period.

**Why it matters**: Investors experience drawdowns psychologically—a 50% loss requires a 100% gain to recover.

### Sharpe Ratio

**What it measures**: Risk-adjusted return.

**Interpretation**:
- < 1: Below-average risk-adjusted returns
- 1-2: Good
- 2-3: Very good
- > 3: Excellent

**Formula**:
```
Sharpe = (E[Return] - Risk-free Rate) / Volatility
```

## Understanding the Distributions

### Normal Distribution

- **Characteristics**: Bell-shaped, symmetric, thin tails
- **Assumption**: Most returns cluster around the mean
- **Limitation**: Underestimates probability of extreme events
- **Use case**: Quick baseline analysis

### Student-t Distribution

- **Characteristics**: Similar to normal but with heavier tails
- **Parameter**: Degrees of freedom (df) controls tail heaviness
  - Lower df = heavier tails
  - As df → ∞, approaches normal distribution
- **Use case**: More realistic modeling of financial returns

## Why Normal and Student-t? (And Not Cauchy)

This simulator uses **Normal** and **Student-t** distributions because they represent the practical spectrum of return modeling in finance. Here's why:

### Why These Two Distributions Work

**Normal Distribution** serves as the baseline because:
- It's mathematically tractable and well-understood
- Central Limit Theorem provides theoretical justification
- Many financial models (Black-Scholes, CAPM) assume normality
- Provides a useful benchmark even if real returns aren't perfectly normal

**Student-t Distribution** is the practical choice for realistic modeling because:
- Captures the fat tails observed in actual market returns
- Has well-defined mean and variance (for df > 2)
- The degrees of freedom parameter allows calibration to historical data
- Widely used by practitioners and risk managers
- Converges to normal as df increases, providing a smooth spectrum

### Why Cauchy Is Too Unrealistic

The Cauchy distribution, while mathematically interesting, is **impractical for real-world portfolio analysis**:

1. **No defined mean or variance**: The Cauchy distribution has undefined first and second moments. This means:
   - Expected portfolio value is undefined
   - Volatility cannot be measured
   - Most standard risk metrics (VaR, CVaR, Sharpe ratio) become meaningless

2. **Sample mean doesn't converge**: Unlike other distributions where the sample mean converges to the true mean with more data, Cauchy's sample mean remains unstable regardless of sample size. This violates basic statistical principles used in finance.

3. **Extreme tails are too extreme**: While real markets do experience tail events, Cauchy's tails are so heavy that simulations regularly produce results where portfolios go to zero or infinity—outcomes that don't reflect actual market behavior.

4. **Cannot be calibrated**: Since Cauchy has no variance, you cannot calibrate it to historical volatility data, making it impossible to use for realistic scenario analysis.

5. **Not used in practice**: No major financial institution or regulatory framework uses Cauchy distributions for risk management precisely because of these limitations.

### The Practical Middle Ground

The combination of Normal and Student-t provides:
- A **lower bound** on risk estimation (Normal)
- A **realistic estimate** capturing fat tails (Student-t)
- A tunable parameter (degrees of freedom) to match observed market behavior

For most portfolios, a Student-t distribution with 4-6 degrees of freedom closely matches the kurtosis observed in equity returns, making it the preferred choice for practitioners who need both accuracy and mathematical tractability.

## Key Findings

Running the simulator typically reveals:

1. **Distribution choice matters significantly for risk estimation**
   - Normal distributions underestimate tail risk
   - Student-t better captures observed market behavior

2. **VaR vs CVaR**
   - CVaR is always greater than or equal to VaR
   - The gap between them indicates tail severity
   - Heavy-tailed distributions show larger gaps

3. **Diversification effects**
   - Multi-asset portfolios have lower volatility than weighted average
   - Correlation assumptions critically affect risk estimates

4. **Typical results for a 100k portfolio with 8% return, 18% volatility**:
   - Normal: VaR ~$15-20k, CVaR ~$20-25k
   - Student-t: VaR ~$18-25k, CVaR ~$25-35k

## API Reference

### MonteCarloSimulator

```python
MonteCarloSimulator(
    initial_investment: float = 100000,
    expected_annual_return: float = 0.08,
    annual_volatility: float = 0.15,
    time_horizon_years: float = 1.0,
    num_simulations: int = 10000,
    time_steps_per_year: int = 252,
    random_seed: Optional[int] = None
)
```

**Methods**:
- `run_simulation(distribution, degrees_of_freedom)` - Run single distribution
- `run_all_distributions(degrees_of_freedom)` - Run all distributions
- `get_summary_statistics(results)` - Get basic statistics

### RiskMetrics

```python
RiskMetrics(risk_free_rate: float = 0.02)
```

**Methods**:
- `calculate_var(final_values, initial, confidence)` - Value at Risk
- `calculate_cvar(final_values, initial, confidence)` - Conditional VaR
- `calculate_max_drawdown(paths)` - Maximum Drawdown
- `calculate_sharpe_ratio(final_values, initial, horizon)` - Sharpe Ratio
- `calculate_sortino_ratio(final_values, initial, horizon)` - Sortino Ratio
- `calculate_all_metrics(results)` - All metrics at once

### RiskVisualizer

```python
RiskVisualizer(figsize: tuple = (10, 6))
```

**Methods**:
- `plot_final_value_distribution(results)` - Histogram
- `plot_var_visualization(results, confidence)` - VaR with cutoff
- `plot_portfolio_paths(results, num_paths)` - Time series
- `plot_complete_analysis(results_dict)` - Full dashboard
- `create_metrics_comparison_table(results_dict)` - Pandas DataFrame

## Example Usage

### Custom Analysis

```python
from monte_carlo_risk import MonteCarloSimulator, DistributionType

# Aggressive growth portfolio
simulator = MonteCarloSimulator(
    initial_investment=50_000,
    expected_annual_return=0.12,  # 12% expected return
    annual_volatility=0.25,       # 25% volatility
    time_horizon_years=5,         # 5-year horizon
    num_simulations=20_000
)

results = simulator.run_simulation(DistributionType.STUDENT_T)
```

### Multi-Asset Portfolio

```python
from monte_carlo_risk.simulation import create_multi_asset_simulator
import numpy as np

# Classic 60/40 portfolio
simulator = create_multi_asset_simulator(
    initial_investment=100_000,
    asset_weights=[0.6, 0.4],
    expected_returns=[0.10, 0.04],
    volatilities=[0.18, 0.06],
    correlation_matrix=np.array([[1.0, 0.2], [0.2, 1.0]])
)
```

## References

1. Jorion, P. (2006). *Value at Risk: The New Benchmark for Managing Financial Risk*
2. McNeil, A.J., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management*
3. Hull, J.C. (2018). *Risk Management and Financial Institutions*

## License

This project is created for educational purposes as part of a university portfolio project.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
