"""
monte_carlo.py
==============
Monte Carlo Risk Simulation for Portfolio Analysis

What this simulates:
  Given today's optimal portfolio weights, what is the DISTRIBUTION of
  possible outcomes over the next 1, 3, and 5 years?

Key risk metrics produced:
  VaR   (Value at Risk)   — worst loss at a given confidence level
  CVaR  (Conditional VaR) — expected loss beyond the VaR threshold
  Probability of loss     — likelihood of ending below starting value
  Probability of 2× gain  — likelihood of doubling investment

Monte Carlo approach:
  Draw N random return scenarios from the fitted distribution.
  Each path is one plausible future for a $1,000,000 portfolio.
  10,000 paths gives a robust probability distribution.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))

OUTPUT_DIR = Path("outputs")
SEED       = 42
PORTFOLIO_VALUE = 1_000_000   # $1M starting portfolio
N_SIMULATIONS   = 10_000
HORIZONS        = {
    "1 Year":  252,
    "3 Years": 756,
    "5 Years": 1260,
}

# Consistent theme
BG, SURFACE, CARD, BORDER = "#0a0c14", "#10131f", "#141826", "#1e2540"
GOLD, GREEN, RED, BLUE, PURPLE = "#d4a843", "#2dd4aa", "#e05c6a", "#5b8fff", "#a078f0"
SILVER, TEXT, MUTED = "#8fa8c8", "#e8ecf4", "#4a5680"


def run_simulation(weights, mu_daily, cov_daily, n_days, n_sims=N_SIMULATIONS):
    """
    Simulate n_sims portfolio paths over n_days trading days.
    Uses multivariate normal returns with the fitted covariance structure.
    Returns terminal wealth values and full paths for a subset.
    """
    np.random.seed(SEED)

    # Portfolio daily stats
    port_mu_d  = float(weights @ mu_daily)
    port_var_d = float(weights @ cov_daily @ weights)
    port_vol_d = np.sqrt(port_var_d)

    # Correlated multivariate shocks → portfolio daily returns
    # Use scalar simulation for speed (already have portfolio weights applied)
    # For path simulation we use the portfolio-level GBM
    dt = 1.0
    drift = port_mu_d - 0.5 * port_var_d

    # Shape: (n_sims, n_days)
    shocks = np.random.standard_normal((n_sims, n_days))
    log_rets = drift * dt + port_vol_d * np.sqrt(dt) * shocks
    log_paths = np.cumsum(log_rets, axis=1)
    price_paths = PORTFOLIO_VALUE * np.exp(log_paths)   # wealth paths

    terminal = price_paths[:, -1]
    return terminal, price_paths


def var_cvar(terminal_values, confidence=0.95):
    """Compute VaR and CVaR at the given confidence level."""
    losses  = PORTFOLIO_VALUE - terminal_values
    var     = np.percentile(losses, confidence * 100)
    cvar    = losses[losses >= var].mean()
    return float(var), float(cvar)


def plot_simulation_paths(price_paths, terminal, label, horizon_label, ax, color):
    """Plot fan of paths on a given axes."""
    n_show = 200
    step   = max(1, len(price_paths) // n_show)
    days   = np.arange(price_paths.shape[1] + 1)

    for path in price_paths[::step, :]:
        ax.plot(days[1:], path / 1e6, color=color, alpha=0.04, linewidth=0.5)

    # Percentile bands
    p5  = np.percentile(price_paths, 5,  axis=0) / 1e6
    p25 = np.percentile(price_paths, 25, axis=0) / 1e6
    p50 = np.percentile(price_paths, 50, axis=0) / 1e6
    p75 = np.percentile(price_paths, 75, axis=0) / 1e6
    p95 = np.percentile(price_paths, 95, axis=0) / 1e6

    ax.fill_between(days[1:], p5,  p95, alpha=0.12, color=color)
    ax.fill_between(days[1:], p25, p75, alpha=0.25, color=color)
    ax.plot(days[1:], p50, color=color, linewidth=2.2, label="Median", zorder=4)
    ax.plot(days[1:], p95, color=color, linewidth=1.0, linestyle=":", alpha=0.7,
            label="95th pct")
    ax.plot(days[1:], p5,  color=RED,   linewidth=1.0, linestyle=":", alpha=0.7,
            label="5th pct")
    ax.axhline(PORTFOLIO_VALUE / 1e6, color=MUTED, linewidth=0.9,
               linestyle="--", alpha=0.6, label="Starting value")


def plot_monte_carlo(opt_results, returns_df, output_dir):
    """
    Multi-panel Monte Carlo visualization:
      Row 1: 3 simulation fan charts (1yr / 3yr / 5yr)
      Row 2: Terminal wealth distributions with VaR / CVaR
    """
    weights   = opt_results["max_sharpe"]["weights"]
    mu_daily  = returns_df.mean().values
    cov_daily = returns_df.cov().values

    horizon_items = list(HORIZONS.items())
    colors_h = [GREEN, GOLD, PURPLE]

    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    fig.patch.set_facecolor(SURFACE)

    risk_table = []

    for col, ((label, n_days), color) in enumerate(zip(horizon_items, colors_h)):
        terminal, paths = run_simulation(weights, mu_daily, cov_daily, n_days)

        # ── Row 1: simulation paths ───────────────────────────────────────────
        ax_top = axes[0, col]
        ax_top.set_facecolor(BG)
        plot_simulation_paths(paths, terminal, label, label, ax_top, color)
        ax_top.set_title(f"Monte Carlo — {label}\n{N_SIMULATIONS:,} paths",
                         color=TEXT, fontsize=10, fontweight="bold")
        ax_top.set_ylabel("Portfolio Value ($M)", color=MUTED, fontsize=9)
        ax_top.set_xlabel("Trading Days", color=MUTED, fontsize=9)
        ax_top.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=MUTED,
                      fontsize=7.5, loc="upper left")
        ax_top.tick_params(colors=MUTED, labelsize=8)
        for sp in ax_top.spines.values(): sp.set_edgecolor(BORDER)

        # Stats
        var95, cvar95 = var_cvar(terminal, 0.95)
        var99, cvar99 = var_cvar(terminal, 0.99)
        p_loss   = (terminal < PORTFOLIO_VALUE).mean()
        p_double = (terminal > PORTFOLIO_VALUE * 2).mean()
        median_w = np.median(terminal) / 1e6
        mean_w   = np.mean(terminal)   / 1e6

        risk_table.append({
            "Horizon":       label,
            "Median ($M)":   round(median_w, 3),
            "Mean ($M)":     round(mean_w, 3),
            "VaR 95% ($K)":  round(var95 / 1e3, 1),
            "CVaR 95% ($K)": round(cvar95 / 1e3, 1),
            "VaR 99% ($K)":  round(var99 / 1e3, 1),
            "P(Loss)":       f"{p_loss*100:.1f}%",
            "P(2×)":         f"{p_double*100:.1f}%",
        })

        # ── Row 2: terminal wealth distribution ───────────────────────────────
        ax_bot = axes[1, col]
        ax_bot.set_facecolor(BG)

        term_m = terminal / 1e6
        bins   = min(80, int(np.sqrt(len(terminal))))
        counts, bin_edges, patches = ax_bot.hist(
            term_m, bins=bins, color=color, alpha=0.75,
            edgecolor=BG, linewidth=0.3
        )

        # Shade VaR / CVaR regions
        var_m  = (PORTFOLIO_VALUE - var95)  / 1e6
        cvar_m = (PORTFOLIO_VALUE - cvar95) / 1e6
        ax_bot.axvline(PORTFOLIO_VALUE / 1e6, color=TEXT, linewidth=1.3,
                       linestyle="--", label=f"Start $1M")
        ax_bot.axvline(var_m,  color=RED,   linewidth=1.5,
                       linestyle="-",  label=f"VaR 95% (${var_m:.2f}M)", zorder=5)
        ax_bot.axvline(cvar_m, color=RED,   linewidth=1.0,
                       linestyle=":", label=f"CVaR 95% (${cvar_m:.2f}M)", zorder=5)

        # Shade loss region
        loss_mask = bin_edges[:-1] < PORTFOLIO_VALUE / 1e6
        for patch, in_loss in zip(patches, loss_mask):
            if in_loss:
                patch.set_facecolor(RED)
                patch.set_alpha(0.5)

        ax_bot.set_xlabel("Terminal Wealth ($M)", color=MUTED, fontsize=9)
        ax_bot.set_ylabel("Frequency", color=MUTED, fontsize=9)
        ax_bot.set_title(
            f"Distribution — {label}\n"
            f"P(Loss)={p_loss*100:.1f}%  P(2×)={p_double*100:.1f}%",
            color=TEXT, fontsize=9.5, fontweight="bold"
        )
        ax_bot.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT,
                      fontsize=7.5, loc="upper right")
        ax_bot.tick_params(colors=MUTED, labelsize=8)
        for sp in ax_bot.spines.values(): sp.set_edgecolor(BORDER)

    fig.suptitle(
        "Monte Carlo Risk Simulation — Max Sharpe Portfolio\n"
        f"Starting value: $1,000,000 · {N_SIMULATIONS:,} simulations · GBM with correlated returns",
        color=TEXT, fontsize=12, fontweight="bold", y=1.01
    )
    fig.tight_layout(pad=2)
    out = output_dir / "monte_carlo.png"
    fig.savefig(out, dpi=155, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  ✓ {out}")

    # Save risk table
    risk_df = pd.DataFrame(risk_table)
    risk_df.to_csv(output_dir / "risk_metrics.csv", index=False)
    print(f"  ✓ outputs/risk_metrics.csv")
    print(f"\n  Risk Summary:")
    print(risk_df.to_string(index=False))

    return out, risk_df


def plot_var_sensitivity(opt_results, returns_df, output_dir):
    """
    Show how VaR changes with confidence level and horizon.
    Executive-friendly sensitivity analysis.
    """
    weights   = opt_results["max_sharpe"]["weights"]
    mu_daily  = returns_df.mean().values
    cov_daily = returns_df.cov().values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    fig.patch.set_facecolor(SURFACE)
    ax1.set_facecolor(BG); ax2.set_facecolor(BG)

    # ── Panel 1: VaR vs confidence level ──────────────────────────────────────
    confidences = np.arange(0.80, 0.9999, 0.005)
    terminal_1y, _ = run_simulation(weights, mu_daily, cov_daily, 252, n_sims=5000)
    vars_1y = [np.percentile(PORTFOLIO_VALUE - terminal_1y, c * 100) / 1e3
               for c in confidences]

    ax1.fill_between(confidences * 100, vars_1y, alpha=0.3, color=RED)
    ax1.plot(confidences * 100, vars_1y, color=RED, linewidth=2.5)
    ax1.axvline(95, color=GOLD, linewidth=1.5, linestyle="--", label="95% (industry standard)")
    ax1.axvline(99, color=PURPLE, linewidth=1.5, linestyle="--", label="99% (regulatory)")

    # Annotate key points
    var95_val = np.percentile(PORTFOLIO_VALUE - terminal_1y, 95) / 1e3
    var99_val = np.percentile(PORTFOLIO_VALUE - terminal_1y, 99) / 1e3
    ax1.annotate(f"VaR 95% = ${var95_val:.0f}K",
                 xy=(95, var95_val), xytext=(88, var95_val + 30),
                 color=GOLD, fontsize=9,
                 arrowprops=dict(arrowstyle="->", color=GOLD, lw=1.0))
    ax1.annotate(f"VaR 99% = ${var99_val:.0f}K",
                 xy=(99, var99_val), xytext=(91, var99_val + 30),
                 color=PURPLE, fontsize=9,
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.0))

    ax1.set_xlabel("Confidence Level (%)", color=MUTED, fontsize=10)
    ax1.set_ylabel("Value at Risk ($K) — 1-Year Horizon", color=MUTED, fontsize=10)
    ax1.set_title("VaR Sensitivity to Confidence Level\n"
                  '"What is my worst-case 1-year loss?"',
                  color=TEXT, fontsize=10, fontweight="bold")
    ax1.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    ax1.tick_params(colors=MUTED, labelsize=9)
    for sp in ax1.spines.values(): sp.set_edgecolor(BORDER)

    # ── Panel 2: Loss probability across horizons ─────────────────────────────
    horizons_d = [21, 63, 126, 252, 504, 756, 1260]
    h_labels   = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y"]

    strategies  = ["max_sharpe", "min_var", "equal_weight"]
    strat_labels = ["Max Sharpe", "Min Variance", "Equal Weight"]
    strat_colors = [GOLD, GREEN, SILVER]

    for strat, slabel, scolor in zip(strategies, strat_labels, strat_colors):
        w = opt_results[strat]["weights"]
        p_losses = []
        for nd in horizons_d:
            term, _ = run_simulation(w, mu_daily, cov_daily, nd, n_sims=3000)
            p_losses.append((term < PORTFOLIO_VALUE).mean() * 100)
        ax2.plot(h_labels, p_losses, color=scolor, linewidth=2.2,
                 marker="o", markersize=7, label=slabel)

    ax2.axhline(50, color=MUTED, linewidth=0.8, linestyle=":", alpha=0.6)
    ax2.text(6.1, 51, "50%", color=MUTED, fontsize=8)
    ax2.set_xlabel("Investment Horizon", color=MUTED, fontsize=10)
    ax2.set_ylabel("Probability of Loss (%)", color=MUTED, fontsize=10)
    ax2.set_title("Probability of Loss vs Time Horizon\n"
                  '"Time in market reduces downside risk"',
                  color=TEXT, fontsize=10, fontweight="bold")
    ax2.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    ax2.set_ylim([0, 65])
    ax2.tick_params(colors=MUTED, labelsize=9)
    for sp in ax2.spines.values(): sp.set_edgecolor(BORDER)

    fig.suptitle("Value at Risk (VaR) Analysis — Risk Sensitivity Dashboard",
                 color=TEXT, fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout(pad=2)
    out = output_dir / "var_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


def run(opt_results=None, returns_df=None):
    print("=" * 60)
    print("  MONTE CARLO RISK SIMULATION")
    print("=" * 60)

    if opt_results is None or returns_df is None:
        from src.portfolio_optimizer import run as opt_run
        opt_results, prices, returns_df = opt_run()

    print(f"\n  Simulations: {N_SIMULATIONS:,}")
    print(f"  Starting portfolio: ${PORTFOLIO_VALUE:,.0f}")
    print(f"  Horizons: 1Y, 3Y, 5Y\n")

    print("[RUNNING SIMULATIONS]")
    plot_monte_carlo(opt_results, returns_df, OUTPUT_DIR)
    plot_var_sensitivity(opt_results, returns_df, OUTPUT_DIR)

    print("\n  Monte Carlo complete.")
    return opt_results, returns_df


if __name__ == "__main__":
    run()
