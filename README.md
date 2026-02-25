# 📊 Capital Analytics — Executive Financial Analytics Suite

> **Production-grade quantitative finance toolkit** for portfolio optimization, risk simulation, and performance attribution.
> Built to institutional standards — the kind of analysis used by hedge funds, pension funds, and family offices.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python)
![scipy](https://img.shields.io/badge/scipy-Optimization-8CAAE6?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-Quantitative-013243?style=flat-square)

---

## 🏛 What This Builds

```
15-Asset Universe (5 Classes)
  Equity:         AAPL MSFT GOOGL AMZN META JPM BAC XOM CVX JNJ PFE
  Fixed Income:   TLT (20yr Treasury)  AGG (Aggregate Bond)
  Alternatives:   GLD (Gold)  VNQ (Real Estate)

               ↓
    Portfolio Optimization (Markowitz Mean-Variance)
    ├── Max Sharpe Ratio Portfolio      → 15.9% return, 9.0% vol, Sharpe 1.21
    ├── Minimum Variance Portfolio      → 5.3% return,  4.8% vol
    ├── Risk Parity Portfolio           → 5.5% return,  6.7% vol
    └── Equal Weight Benchmark         → 5.6% return, 10.2% vol

               ↓
    Efficient Frontier + Capital Market Line
    8,000 random portfolios · All individually assessed

               ↓
    Monte Carlo Risk Simulation (10,000 paths × 3 horizons)
    ├── 1-Year:  Median $1.17M  · VaR95 $5.1K   · P(Loss) 4.5%
    ├── 3-Year:  Median $1.59M  · P(2×) 6.3%
    └── 5-Year:  Median $2.16M  · P(2×) 64.9%   · P(Loss) 0.0%
```

---

## 📁 Project Structure

```
financial-analytics/
├── src/
│   ├── market_data.py          # Correlated GBM price simulation (Cholesky)
│   ├── portfolio_optimizer.py  # Markowitz optimization + all visualizations
│   └── monte_carlo.py          # Risk simulation, VaR, CVaR, path analysis
├── main.py                     # One-command full pipeline runner
├── outputs/
│   ├── efficient_frontier.png  # Frontier cloud + CML + key portfolios
│   ├── sharpe_explainer.png    # Sharpe ratio explained + bar comparison
│   ├── portfolio_weights.png   # Weight pies across 4 strategies
│   ├── performance_comparison.png  # Cumulative returns + drawdown
│   ├── correlation_heatmap.png # Asset correlation matrix
│   ├── monte_carlo.png         # Fan charts + terminal distributions
│   ├── var_analysis.png        # VaR sensitivity + P(loss) by horizon
│   ├── optimal_weights.csv     # Weight vectors for all strategies
│   └── risk_metrics.csv        # VaR, CVaR, probability metrics
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/muhammad-ali-dev0/Financial-Analytics.git
cd Financial-Analytics
pip install numpy pandas matplotlib scipy

# Run full pipeline (~20 seconds)
python main.py

# Or run individual modules
python src/market_data.py        # Generate market data
python src/portfolio_optimizer.py # Optimize + frontier
python src/monte_carlo.py        # Risk simulation
```

---

## 📐 Methodology

### 1. Market Data — Correlated GBM

```python
# Cholesky decomposition for correlated asset returns
L = np.linalg.cholesky(corr_matrix)
Z_raw  = np.random.standard_normal((T, N))
Z_corr = Z_raw @ L.T                          # Correlated shocks
log_rets = drift + vol * Z_corr               # GBM log returns
```

Tech stocks (AAPL↔MSFT: ρ=0.78), bond diversification (TLT↔AAPL: ρ=-0.15),
gold as uncorrelated hedge (GLD↔AAPL: ρ=0.05).

### 2. Portfolio Optimization — Mean-Variance

```python
# Maximize Sharpe ratio via SLSQP (multi-start to avoid local minima)
def neg_sharpe(weights, mu, cov):
    ret = weights @ mu
    vol = sqrt(weights @ cov @ weights)
    return -(ret - RISK_FREE) / vol

result = minimize(neg_sharpe, w0, bounds=[(0,1)]*N,
                  constraints=[{"type":"eq","fun":lambda w: sum(w)-1}])
```

The efficient frontier is traced by solving 120 target-return sub-problems.

### 3. Risk Parity

```python
# Each asset contributes equally to total portfolio risk
# Marginal Risk Contribution × weight = constant for all assets
MRC = cov @ weights / portfolio_vol
TRC = weights * MRC    # Total Risk Contribution
# Minimise: sum((TRC_i - target)^2)
```

### 4. Monte Carlo Simulation

```python
# Portfolio-level GBM: 10,000 paths × N trading days
drift  = port_mu_daily - 0.5 * port_var_daily
shocks = np.random.standard_normal((N_SIMS, N_DAYS))
log_paths = np.cumsum(drift + port_vol * shocks, axis=1)
wealth_paths = PORTFOLIO_VALUE * np.exp(log_paths)
```

VaR at 95%: the worst loss exceeded by only 5% of scenarios.
CVaR: the *average* loss in those worst 5% scenarios (tail risk).

---

## 📊 The Sharpe Ratio — Explained

**Formula:** `Sharpe = (Portfolio Return − Risk-Free Rate) / Volatility`

**In plain English:** How much extra return do you earn per unit of risk?

| Sharpe | Interpretation |
|--------|----------------|
| < 0    | Destroys value — worse than holding T-bills |
| 0–1    | Return doesn't compensate for risk |
| 1–2    | Good — institutional quality |
| 2–3    | Excellent — top-tier funds |
| > 3    | Elite — extremely rare in practice |

**Why it beats raw returns:** A 20% return with 30% volatility (Sharpe 0.50)
is objectively worse than 12% with 7% volatility (Sharpe 1.00). The second
portfolio earns more reward per unit of stomach-turning drawdown.

---

## 💼 Real-World Applications

- **Family Office / HNW**: Optimal allocation across asset classes for $1M+ portfolios
- **Pension Funds**: Liability-driven investing with VaR constraints
- **Hedge Funds**: Strategy evaluation by Sharpe, Calmar, and information ratio
- **Wealth Management**: Client-facing risk scenario analysis
- **Robo-Advisors**: Automated rebalancing to frontier portfolios

