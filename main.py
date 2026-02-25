"""
main.py
=======
Executive Financial Analytics — Full Pipeline Runner

Runs all analyses in sequence:
  1. Market data generation
  2. Portfolio optimization (Efficient Frontier, Max Sharpe, Min Var, Risk Parity)
  3. Monte Carlo simulation (VaR, CVaR, path distribution)
  4. All visualizations → outputs/

Usage:
  cd financial-analytics
  python main.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

def main():
    t0 = time.time()
    print("=" * 60)
    print("  EXECUTIVE FINANCIAL ANALYTICS PIPELINE")
    print("=" * 60)

    # Step 1: Market data
    print("\n[1/3] Generating market data...")
    from src.market_data import run as gen_data
    prices, returns, corr = gen_data()

    # Step 2: Portfolio optimization
    print("\n[2/3] Portfolio optimization...")
    from src.portfolio_optimizer import run as optimize
    results, prices, returns_df = optimize()

    # Step 3: Monte Carlo
    print("\n[3/3] Monte Carlo simulation...")
    from src.monte_carlo import run as simulate
    simulate(results, returns_df)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  COMPLETE — {elapsed:.1f}s")
    print(f"{'=' * 60}")
    print("\n  Outputs generated:")
    for f in sorted(Path("outputs").glob("*.png")):
        print(f"    {f}")
    for f in sorted(Path("outputs").glob("*.csv")):
        print(f"    {f}")


if __name__ == "__main__":
    main()
