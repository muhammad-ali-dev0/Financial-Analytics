"""
market_data.py
==============
Generates realistic synthetic daily price series for a universe of assets.
Simulates correlated returns using Cholesky decomposition so the correlation
structure mirrors real-world equity markets (e.g. tech stocks move together).

Assets modelled:
  EQUITY: AAPL, MSFT, GOOGL, AMZN, META  (high-growth tech)
          JPM, BAC                         (financials, lower vol)
          XOM, CVX                         (energy, commodity-linked)
          JNJ, PFE                         (defensive healthcare)
  FIXED INCOME: TLT (20yr treasury), AGG (agg bond)
  ALTERNATIVES: GLD (gold), VNQ (real estate)
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
np.random.seed(SEED)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

TRADING_DAYS = 1260   # 5 years
START_PRICE  = 100.0

# ── Asset universe ────────────────────────────────────────────────────────────
# (ticker, ann_return, ann_vol, starting_price)
ASSETS = {
    "AAPL":  (0.22, 0.28, 182.0),
    "MSFT":  (0.20, 0.25, 374.0),
    "GOOGL": (0.18, 0.27, 140.0),
    "AMZN":  (0.17, 0.30, 178.0),
    "META":  (0.25, 0.38, 485.0),
    "JPM":   (0.12, 0.22, 195.0),
    "BAC":   (0.10, 0.24, 37.0),
    "XOM":   (0.09, 0.20, 108.0),
    "CVX":   (0.08, 0.22, 156.0),
    "JNJ":   (0.07, 0.14, 158.0),
    "PFE":   (0.05, 0.18, 27.0),
    "TLT":   (0.04, 0.14, 92.0),
    "AGG":   (0.03, 0.06, 97.0),
    "GLD":   (0.08, 0.15, 185.0),
    "VNQ":   (0.09, 0.19, 88.0),
}

TICKERS  = list(ASSETS.keys())
N_ASSETS = len(TICKERS)

# ── Realistic correlation matrix (upper triangle) ────────────────────────────
# Tech stocks cluster together; bonds negative correl with equities; gold low correl
CORR_VALUES = {
    ("AAPL","MSFT"):0.78, ("AAPL","GOOGL"):0.72, ("AAPL","AMZN"):0.68,
    ("AAPL","META"):0.65, ("MSFT","GOOGL"):0.74, ("MSFT","AMZN"):0.70,
    ("MSFT","META"):0.62, ("GOOGL","AMZN"):0.73, ("GOOGL","META"):0.66,
    ("AMZN","META"):0.64,
    ("AAPL","JPM"):0.45,  ("AAPL","BAC"):0.42,
    ("MSFT","JPM"):0.43,  ("JPM","BAC"):0.82,
    ("XOM","CVX"):0.88,
    ("JPM","XOM"):0.35,   ("JPM","CVX"):0.32,
    ("JNJ","PFE"):0.55,
    ("AAPL","JNJ"):0.25,  ("AAPL","PFE"):0.22,
    ("TLT","AAPL"):-0.15, ("TLT","MSFT"):-0.12, ("TLT","JPM"):-0.08,
    ("AGG","TLT"):0.85,   ("AGG","AAPL"):-0.10,
    ("GLD","AAPL"):0.05,  ("GLD","TLT"):0.15,  ("GLD","AGG"):0.12,
    ("VNQ","AAPL"):0.38,  ("VNQ","JPM"):0.42,  ("VNQ","TLT"):0.10,
}

def build_corr_matrix():
    C = np.eye(N_ASSETS)
    for (a, b), v in CORR_VALUES.items():
        if a in TICKERS and b in TICKERS:
            i, j = TICKERS.index(a), TICKERS.index(b)
            C[i, j] = C[j, i] = v
    # Ensure positive semi-definite
    eigvals = np.linalg.eigvalsh(C)
    if eigvals.min() < 0:
        C += np.eye(N_ASSETS) * (-eigvals.min() + 1e-6)
        d = np.sqrt(np.diag(C))
        C = C / np.outer(d, d)
    return C


def generate_prices(corr: np.ndarray) -> pd.DataFrame:
    """Simulate correlated GBM paths for all assets."""
    dt = 1 / 252
    vols       = np.array([ASSETS[t][1] for t in TICKERS])
    ann_rets   = np.array([ASSETS[t][0] for t in TICKERS])
    start_pxs  = np.array([ASSETS[t][2] for t in TICKERS])

    # Cholesky factor for correlated shocks
    L = np.linalg.cholesky(corr)

    drifts  = (ann_rets - 0.5 * vols**2) * dt
    diffuse = vols * np.sqrt(dt)

    # Draw uncorrelated normals, then correlate
    Z_raw   = np.random.standard_normal((TRADING_DAYS, N_ASSETS))
    Z_corr  = Z_raw @ L.T

    log_rets = drifts + diffuse * Z_corr  # (T, N)
    log_prices = np.cumsum(log_rets, axis=0)

    # Convert to price paths
    prices = start_pxs * np.exp(log_prices)
    prices = np.vstack([start_pxs, prices])   # prepend day-0

    dates = pd.bdate_range(end="2024-12-31", periods=TRADING_DAYS + 1)
    df = pd.DataFrame(prices, index=dates, columns=TICKERS)
    return df


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def run():
    print("Generating synthetic market data...")
    corr = build_corr_matrix()
    prices = generate_prices(corr)
    returns = compute_returns(prices)

    prices.to_csv(OUTPUT_DIR / "prices.csv")
    returns.to_csv(OUTPUT_DIR / "returns.csv")

    print(f"  Assets:       {len(TICKERS)}")
    print(f"  Trading days: {len(returns)}")
    print(f"  Date range:   {returns.index[0].date()} → {returns.index[-1].date()}")

    ann_ret  = returns.mean() * 252
    ann_vol  = returns.std()  * np.sqrt(252)
    print(f"\n  {'Ticker':<8} {'Ann.Ret':>9} {'Ann.Vol':>9}")
    for t in TICKERS:
        print(f"  {t:<8} {ann_ret[t]:>8.1%} {ann_vol[t]:>8.1%}")

    return prices, returns, corr


if __name__ == "__main__":
    run()
