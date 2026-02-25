"""
portfolio_optimizer.py
======================
Mean-Variance Portfolio Optimization (Markowitz, 1952)

Produces:
  1. Efficient Frontier  — risk/return tradeoff curve
  2. Maximum Sharpe Ratio portfolio
  3. Minimum Variance portfolio
  4. Equal-weight benchmark
  5. Risk-parity portfolio
  6. All visualizations

What the Sharpe Ratio means (explained for non-quants):
  Sharpe = (Portfolio Return - Risk-Free Rate) / Portfolio Volatility
  → How much EXTRA return do you earn per unit of risk taken?
  → Sharpe > 1.0 is good. > 2.0 is exceptional. > 3.0 is elite.
  → A higher Sharpe means you're being paid more per risk dollar.
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import minimize, differential_evolution
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.market_data import run as load_data, TICKERS, ASSETS

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RISK_FREE   = 0.05   # 5% — approximate 2024 T-bill rate
N_SIM       = 8_000  # random portfolios for frontier cloud
SEED        = 42

# ── Visual theme ──────────────────────────────────────────────────────────────
BG      = "#0a0c14"
SURFACE = "#10131f"
CARD    = "#141826"
BORDER  = "#1e2540"
GOLD    = "#d4a843"
SILVER  = "#8fa8c8"
GREEN   = "#2dd4aa"
RED     = "#e05c6a"
BLUE    = "#5b8fff"
PURPLE  = "#a078f0"
TEXT    = "#e8ecf4"
MUTED   = "#4a5680"

def apply_theme(fig, axes):
    fig.patch.set_facecolor(SURFACE)
    if not hasattr(axes, '__iter__'):
        axes = [axes]
    for ax in (list(axes) if hasattr(axes, 'flat') else axes):
        ax = ax if not hasattr(axes, 'flat') else ax
        ax.set_facecolor(BG)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
    return fig


# ── Core math ─────────────────────────────────────────────────────────────────

def portfolio_stats(weights, mu, cov):
    """Annualised return, volatility, Sharpe for a weight vector."""
    ret = float(weights @ mu)
    vol = float(np.sqrt(weights @ cov @ weights))
    sharpe = (ret - RISK_FREE) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def neg_sharpe(weights, mu, cov):
    r, v, s = portfolio_stats(weights, mu, cov)
    return -s


def portfolio_vol(weights, mu, cov):
    return portfolio_stats(weights, mu, cov)[1]


def optimize_portfolio(mu, cov, n_assets, objective="sharpe", target_ret=None, allow_short=False):
    """
    Solve the Markowitz optimization problem.

    Objectives:
      'sharpe'  → maximize Sharpe ratio (max return per unit risk)
      'minvar'  → minimize portfolio variance (safest portfolio)
      'target'  → minimize variance for a given target return level
    """
    bounds = ((-0.20, 1.0) if allow_short else (0.0, 1.0),) * n_assets
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    if objective == "target" and target_ret is not None:
        constraints.append({
            "type": "eq",
            "fun": lambda w: portfolio_stats(w, mu, cov)[0] - target_ret
        })

    fn = {
        "sharpe": neg_sharpe,
        "minvar": portfolio_vol,
        "target": portfolio_vol,
    }[objective]

    # Multi-start to avoid local minima
    best_result = None
    for seed_w in [np.ones(n_assets)/n_assets,
                   np.random.dirichlet(np.ones(n_assets)),
                   np.random.dirichlet(np.ones(n_assets))]:
        res = minimize(
            fn, seed_w, args=(mu, cov),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-9}
        )
        if res.success and (best_result is None or res.fun < best_result.fun):
            best_result = res

    return best_result


def compute_efficient_frontier(mu, cov, n_assets, n_points=120):
    """Trace the efficient frontier by solving target-return problems."""
    min_r_res = optimize_portfolio(mu, cov, n_assets, objective="minvar")
    max_r_res = optimize_portfolio(mu, cov, n_assets, objective="sharpe")

    min_r = portfolio_stats(min_r_res.x, mu, cov)[0]
    # Upper bound: max individual asset return
    max_r = mu.max() * 0.98

    targets = np.linspace(min_r + 1e-4, max_r, n_points)
    frontier_vols, frontier_rets = [], []

    for target in targets:
        res = optimize_portfolio(mu, cov, n_assets, objective="target", target_ret=target)
        if res and res.success:
            r, v, _ = portfolio_stats(res.x, mu, cov)
            frontier_vols.append(v)
            frontier_rets.append(r)

    return np.array(frontier_vols), np.array(frontier_rets)


def random_portfolios(mu, cov, n_assets, n=N_SIM):
    """Generate random weight vectors to visualise the feasible set."""
    np.random.seed(SEED)
    rets, vols, sharpes = [], [], []
    for _ in range(n):
        w = np.random.dirichlet(np.ones(n_assets))
        r, v, s = portfolio_stats(w, mu, cov)
        rets.append(r); vols.append(v); sharpes.append(s)
    return np.array(vols), np.array(rets), np.array(sharpes)


def risk_parity_weights(cov, n_assets):
    """
    Risk-parity: each asset contributes equally to total portfolio risk.
    Used by Ray Dalio's All-Weather fund.
    """
    def risk_contribution_error(w):
        w = np.abs(w); w /= w.sum()
        port_vol = np.sqrt(w @ cov @ w)
        mrc = cov @ w / port_vol          # Marginal Risk Contribution
        trc = w * mrc                      # Total Risk Contribution
        target = port_vol / n_assets
        return np.sum((trc - target)**2)

    result = minimize(
        risk_contribution_error,
        np.ones(n_assets) / n_assets,
        method="SLSQP",
        bounds=[(0.001, 1.0)] * n_assets,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
        options={"maxiter": 2000, "ftol": 1e-12}
    )
    w = np.abs(result.x); w /= w.sum()
    return w


# ── Visualizations ────────────────────────────────────────────────────────────

def plot_efficient_frontier(mu, cov, tickers, results, output_dir):
    """
    Main efficient frontier chart with:
    - Random portfolio cloud (coloured by Sharpe)
    - Efficient frontier curve
    - Key portfolios labelled
    - Capital Market Line from risk-free rate
    """
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_facecolor(BG)
    fig.patch.set_facecolor(SURFACE)

    n = len(tickers)
    rand_vols, rand_rets, rand_sharpes = random_portfolios(mu, cov, n)

    # Portfolio cloud coloured by Sharpe
    cmap = LinearSegmentedColormap.from_list("sq", [MUTED, SILVER, GOLD], N=256)
    sc = ax.scatter(rand_vols * 100, rand_rets * 100, c=rand_sharpes,
                    cmap=cmap, s=6, alpha=0.55, zorder=2, linewidths=0)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.7)
    cbar.set_label("Sharpe Ratio", color=MUTED, fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=MUTED, labelsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED)
    cbar.ax.set_facecolor(SURFACE)

    # Efficient frontier line
    ef_vols, ef_rets = compute_efficient_frontier(mu, cov, n)
    ax.plot(ef_vols * 100, ef_rets * 100, color=GOLD, linewidth=2.8,
            zorder=5, label="Efficient Frontier", alpha=0.95)

    # Capital Market Line (CML) — from risk-free to Max Sharpe
    msr = results["max_sharpe"]
    msr_v, msr_r = msr["vol"], msr["ret"]
    slope = (msr_r - RISK_FREE) / msr_v
    cml_vols = np.linspace(0, msr_v * 1.35, 60)
    cml_rets  = RISK_FREE + slope * cml_vols
    ax.plot(cml_vols * 100, cml_rets * 100, color=BLUE, linewidth=1.5,
            linestyle="--", zorder=4, label="Capital Market Line", alpha=0.8)

    # Key portfolios
    portfolios = [
        ("max_sharpe",   "★ Max Sharpe",    GOLD,   230, 16),
        ("min_var",      "▼ Min Variance",   GREEN,  190, 12),
        ("equal_weight", "◆ Equal Weight",   SILVER, 190, 12),
        ("risk_parity",  "● Risk Parity",    PURPLE, 190, 12),
    ]
    for key, label, color, ms, fs in portfolios:
        p = results[key]
        ax.scatter(p["vol"]*100, p["ret"]*100, s=ms, color=color,
                   zorder=8, edgecolors="white", linewidths=0.8)
        ax.annotate(
            f'{label}\n  Ret: {p["ret"]*100:.1f}%  Vol: {p["vol"]*100:.1f}%\n  Sharpe: {p["sharpe"]:.2f}',
            xy=(p["vol"]*100, p["ret"]*100),
            xytext=(p["vol"]*100 + 1.5, p["ret"]*100 + 0.8),
            fontsize=8, color=color,
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0),
            bbox=dict(boxstyle="round,pad=0.3", facecolor=CARD, edgecolor=color, alpha=0.9),
            zorder=9
        )

    # Risk-free rate marker
    ax.axhline(RISK_FREE * 100, color=MUTED, linewidth=0.8, linestyle=":",
               alpha=0.6, zorder=1)
    ax.text(0.5, RISK_FREE * 100 + 0.15, f"Risk-Free Rate ({RISK_FREE*100:.0f}%)",
            color=MUTED, fontsize=8)

    # Individual assets
    for i, t in enumerate(tickers):
        r, v = float(mu[i]), float(np.sqrt(cov[i, i]))
        ax.scatter(v*100, r*100, s=45, color=RED, zorder=6, alpha=0.7, marker="D")
        ax.text(v*100 + 0.2, r*100, t, fontsize=7.5, color=RED, alpha=0.85, zorder=7)

    ax.set_xlabel("Annualised Volatility (%)", color=MUTED, fontsize=10)
    ax.set_ylabel("Annualised Return (%)",     color=MUTED, fontsize=10)
    ax.set_title("Efficient Frontier — Mean-Variance Optimization\n"
                 "Portfolio universe: 15 assets across Equities, Fixed Income & Alternatives",
                 color=TEXT, fontsize=12, fontweight="bold", pad=16)
    ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9, loc="lower right")
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    fig.tight_layout()
    out = output_dir / "efficient_frontier.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


def plot_sharpe_explainer(results, output_dir):
    """
    Visual explanation of the Sharpe Ratio for executive audiences.
    Shows what it means in plain English.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.patch.set_facecolor(SURFACE)

    # ── Panel 1: Sharpe ratio anatomy ────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor(BG)

    portfolios_to_show = {
        "Max Sharpe":    (results["max_sharpe"]["ret"],    results["max_sharpe"]["vol"],    GOLD),
        "Min Variance":  (results["min_var"]["ret"],       results["min_var"]["vol"],       GREEN),
        "Equal Weight":  (results["equal_weight"]["ret"],  results["equal_weight"]["vol"],  SILVER),
        "Risk Parity":   (results["risk_parity"]["ret"],   results["risk_parity"]["vol"],   PURPLE),
    }

    vols = np.linspace(0.01, 0.30, 300)
    for name, (ret, vol, color) in portfolios_to_show.items():
        sharpe = (ret - RISK_FREE) / vol
        # Draw the slope line from risk-free
        line_vols = np.array([0.0, vol])
        line_rets  = RISK_FREE + sharpe * line_vols
        ax.plot(line_vols*100, line_rets*100, color=color, linewidth=1.5, alpha=0.6)
        ax.scatter(vol*100, ret*100, s=120, color=color, zorder=5,
                   edgecolors="white", linewidths=0.7, label=f"{name} (S={sharpe:.2f})")

    ax.scatter(0, RISK_FREE*100, s=80, color=TEXT, zorder=6, marker="*")
    ax.text(0.3, RISK_FREE*100 + 0.3, "Risk-Free\nRate (5%)", color=MUTED, fontsize=7.5)
    ax.set_xlabel("Volatility (%)", color=MUTED, fontsize=9)
    ax.set_ylabel("Return (%)",     color=MUTED, fontsize=9)
    ax.set_title("Sharpe = Slope of Return Line\nHigher slope = better risk-adjusted return",
                 color=TEXT, fontsize=9, fontweight="bold")
    ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    # ── Panel 2: Sharpe ratio bar comparison ─────────────────────────────────
    ax = axes[1]
    ax.set_facecolor(BG)

    port_names   = ["Max\nSharpe", "Risk\nParity", "Min\nVariance", "Equal\nWeight", "S&P 500\nBenchmark"]
    sharpe_vals  = [
        results["max_sharpe"]["sharpe"],
        results["risk_parity"]["sharpe"],
        results["min_var"]["sharpe"],
        results["equal_weight"]["sharpe"],
        0.72,   # Approximate S&P 500 long-run Sharpe
    ]
    colors = [GOLD, PURPLE, GREEN, SILVER, RED]
    bars = ax.barh(port_names[::-1], sharpe_vals[::-1], color=colors[::-1],
                   edgecolor=BG, linewidth=0.5, height=0.55)

    for bar, v in zip(bars, sharpe_vals[::-1]):
        ax.text(v + 0.02, bar.get_y() + bar.get_height()/2,
                f"{v:.2f}", va="center", fontsize=10, color=TEXT, fontweight="bold")

    ax.axvline(1.0, color=MUTED, linewidth=1.2, linestyle="--", alpha=0.7)
    ax.text(1.02, -0.6, "Good\n(1.0)", color=MUTED, fontsize=7.5)
    ax.axvline(2.0, color=GOLD, linewidth=1.2, linestyle="--", alpha=0.5)
    ax.text(2.02, -0.6, "Excellent\n(2.0)", color=GOLD, fontsize=7.5)

    ax.set_xlabel("Sharpe Ratio", color=MUTED, fontsize=9)
    ax.set_title("Sharpe Ratio Comparison\n>1.0 good · >2.0 excellent · >3.0 elite",
                 color=TEXT, fontsize=9, fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    # ── Panel 3: Sharpe ratio plain English ───────────────────────────────────
    ax = axes[2]
    ax.set_facecolor(BG)
    ax.axis("off")

    text_blocks = [
        ("WHAT IS THE SHARPE RATIO?", GOLD, 11, "bold", "normal"),
        ("", TEXT, 8, "normal", "normal"),
        ("Sharpe = (Return - Risk-Free Rate) / Volatility", SILVER, 9, "normal", "normal"),
        ("", TEXT, 8, "normal", "normal"),
        ("Plain English: How much extra return do you", TEXT, 8.5, "normal", "normal"),
        ("earn for each unit of risk you take on?", TEXT, 8.5, "normal", "normal"),
        ("", TEXT, 7, "normal", "normal"),
        ("-- INTERPRETATION --", MUTED, 8, "bold", "normal"),
        ("< 0    Worse than T-bills. No reason to invest.", RED,    8.5, "normal", "normal"),
        ("0-1    Return doesn't justify the risk.", SILVER, 8.5, "normal", "normal"),
        ("1-2    Good. Acceptable for most strategies.", GREEN,  8.5, "normal", "normal"),
        ("2-3    Excellent. Institutional quality.", GOLD,   8.5, "normal", "normal"),
        ("> 3    Elite. Rare in practice.", GOLD,   8.5, "bold", "normal"),
        ("", TEXT, 7, "normal", "normal"),
        ("-- EXAMPLE --", MUTED, 8, "bold", "normal"),
        ("Portfolio A: 15% return, 12% vol => Sharpe 0.83", SILVER, 8.5, "normal", "normal"),
        ("Portfolio B: 12% return,  7% vol => Sharpe 1.00", GREEN,  8.5, "normal", "normal"),
        ("B is better — same profit, half the stomach ache.", TEXT, 8.5, "normal", "italic"),
        ("", TEXT, 7, "normal", "normal"),
        ("-- WHY IT MATTERS --", MUTED, 8, "bold", "normal"),
        ("Used by every major hedge fund, pension fund,", TEXT, 8.5, "normal", "normal"),
        ("and asset manager to evaluate strategies.", TEXT, 8.5, "normal", "normal"),
        ("It's the gold standard of risk-adjusted return.", TEXT, 8.5, "normal", "normal"),
    ]

    y = 0.97
    for txt, color, size, weight, style in text_blocks:
        ax.text(0.04, y, txt, transform=ax.transAxes,
                color=color, fontsize=size, fontweight=weight, fontstyle=style,
                va="top", family="monospace")
        y -= 0.042 if txt else 0.022

    ax.set_title("Sharpe Ratio — Plain English Guide",
                 color=TEXT, fontsize=9, fontweight="bold")

    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    fig.suptitle("Risk-Adjusted Performance — The Sharpe Ratio Explained",
                 color=TEXT, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout(pad=2)
    out = output_dir / "sharpe_explainer.png"
    fig.savefig(out, dpi=155, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


def plot_weights(results, tickers, output_dir):
    """Stacked weight comparison across all strategies."""
    strategies  = ["max_sharpe", "min_var", "equal_weight", "risk_parity"]
    labels      = ["Max Sharpe", "Min Variance", "Equal Weight", "Risk Parity"]
    colors_tickers = plt.cm.tab20(np.linspace(0, 1, len(tickers)))

    fig, axes = plt.subplots(1, 4, figsize=(15, 6))
    fig.patch.set_facecolor(SURFACE)

    for ax, strat, label in zip(axes, strategies, labels):
        ax.set_facecolor(BG)
        weights = results[strat]["weights"]
        # Sort by weight descending
        idx  = np.argsort(weights)[::-1]
        mask = weights[idx] > 0.002
        w_show = weights[idx][mask]
        t_show = [tickers[i] for i in idx[mask]]
        c_show = [colors_tickers[i] for i in idx[mask]]

        wedges, texts, autotexts = ax.pie(
            w_show, labels=t_show, colors=c_show,
            autopct=lambda p: f"{p:.1f}%" if p > 3 else "",
            startangle=90,
            pctdistance=0.75,
            wedgeprops={"edgecolor": BG, "linewidth": 1.5},
        )
        for t in texts:
            t.set_color(MUTED); t.set_fontsize(7.5)
        for at in autotexts:
            at.set_color(TEXT); at.set_fontsize(7)

        r, v, s = results[strat]["ret"], results[strat]["vol"], results[strat]["sharpe"]
        ax.set_title(f"{label}\nRet {r*100:.1f}% · Vol {v*100:.1f}% · Sharpe {s:.2f}",
                     color=TEXT, fontsize=9, fontweight="bold", pad=8)
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    fig.suptitle("Portfolio Weights — Comparison Across Strategies",
                 color=TEXT, fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = output_dir / "portfolio_weights.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


def plot_performance_comparison(prices, results, tickers, output_dir):
    """Cumulative return paths for each optimized portfolio vs S&P benchmark."""
    returns_df = prices.pct_change().dropna()

    strategies  = ["max_sharpe", "min_var", "equal_weight", "risk_parity"]
    labels      = ["Max Sharpe ★", "Min Variance", "Equal Weight", "Risk Parity"]
    colors      = [GOLD, GREEN, SILVER, PURPLE]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 10), gridspec_kw={"height_ratios": [2, 1]})
    fig.patch.set_facecolor(SURFACE)
    ax1.set_facecolor(BG); ax2.set_facecolor(BG)

    # Synthetic S&P 500 benchmark (market-cap-weighted tickers)
    sp500_weights = np.array([0.20, 0.18, 0.10, 0.09, 0.07, 0.06, 0.04,
                               0.04, 0.03, 0.04, 0.03, 0.04, 0.03, 0.03, 0.02])
    sp500_weights /= sp500_weights.sum()

    benchmark_daily = returns_df.values @ sp500_weights
    benchmark_cum   = (1 + benchmark_daily).cumprod()
    ax1.plot(returns_df.index, (benchmark_cum - 1) * 100,
             color=RED, linewidth=1.8, linestyle="--",
             label="S&P 500 Benchmark", alpha=0.9, zorder=3)

    perf_data = {}
    for strat, label, color in zip(strategies, labels, colors):
        w = results[strat]["weights"]
        daily_rets  = returns_df.values @ w
        cum_rets    = (1 + daily_rets).cumprod()
        total_ret   = (cum_rets[-1] - 1) * 100
        ann_ret     = results[strat]["ret"] * 100
        max_dd      = _max_drawdown(cum_rets)
        perf_data[label] = {"total": total_ret, "ann": ann_ret,
                             "sharpe": results[strat]["sharpe"],
                             "max_dd": max_dd, "color": color}

        ax1.plot(returns_df.index, (cum_rets - 1) * 100,
                 color=color, linewidth=2.0, label=f"{label} ({total_ret:+.0f}%)", zorder=4)

    ax1.fill_between(returns_df.index, 0, (benchmark_cum - 1) * 100,
                     alpha=0.06, color=RED)
    ax1.axhline(0, color=MUTED, linewidth=0.8, alpha=0.5)
    ax1.set_ylabel("Cumulative Return (%)", color=MUTED, fontsize=10)
    ax1.set_title("Portfolio Performance vs S&P 500 Benchmark — 5-Year Simulation",
                  color=TEXT, fontsize=12, fontweight="bold")
    ax1.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9, loc="upper left")
    ax1.tick_params(colors=MUTED, labelsize=9)
    for sp in ax1.spines.values(): sp.set_edgecolor(BORDER)

    # ── Drawdown chart ────────────────────────────────────────────────────────
    w = results["max_sharpe"]["weights"]
    daily = returns_df.values @ w
    cum   = (1 + daily).cumprod()
    running_max = np.maximum.accumulate(cum)
    drawdown    = (cum - running_max) / running_max * 100
    ax2.fill_between(returns_df.index, drawdown, 0, alpha=0.6, color=RED)
    ax2.plot(returns_df.index, drawdown, color=RED, linewidth=1.2, alpha=0.9)
    ax2.axhline(0, color=MUTED, linewidth=0.8)
    ax2.set_ylabel("Max Sharpe Drawdown (%)", color=MUTED, fontsize=9)
    ax2.set_xlabel("Date", color=MUTED, fontsize=10)
    ax2.tick_params(colors=MUTED, labelsize=9)
    ax2.set_title("Drawdown Profile — Max Sharpe Portfolio", color=TEXT, fontsize=10)
    for sp in ax2.spines.values(): sp.set_edgecolor(BORDER)

    fig.tight_layout(pad=2)
    out = output_dir / "performance_comparison.png"
    fig.savefig(out, dpi=155, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  ✓ {out}")

    return out, perf_data


def _max_drawdown(cum_rets):
    running_max = np.maximum.accumulate(cum_rets)
    dd = (cum_rets - running_max) / running_max
    return float(dd.min() * 100)


def plot_correlation_heatmap(returns_df, tickers, output_dir):
    """Asset correlation matrix heatmap."""
    corr = returns_df.corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_facecolor(BG); fig.patch.set_facecolor(SURFACE)

    cmap = LinearSegmentedColormap.from_list("rg", [RED, BG, GREEN], N=256)
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Pearson Correlation", color=MUTED, fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=MUTED, labelsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED)
    cbar.ax.set_facecolor(SURFACE)

    n = len(tickers)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(tickers, rotation=45, ha="right", fontsize=9, color=MUTED)
    ax.set_yticklabels(tickers, fontsize=9, color=MUTED)

    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            color = TEXT if abs(v) < 0.5 else BG
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color=color, fontweight="bold" if abs(v) > 0.7 else "normal")

    ax.set_title("Asset Correlation Matrix — Diversification Opportunities",
                 color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax.tick_params(colors=MUTED)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    fig.tight_layout()
    out = output_dir / "correlation_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def run():
    print("=" * 60)
    print("  PORTFOLIO OPTIMIZER")
    print("=" * 60)

    # Load data
    prices, daily_returns, corr = load_data()
    returns_df = prices.pct_change().dropna()
    n = len(TICKERS)

    mu  = daily_returns.mean().values * 252
    cov = daily_returns.cov().values  * 252

    print("\n[OPTIMIZING PORTFOLIOS]")
    np.random.seed(SEED)

    # Max Sharpe
    print("  Solving Max Sharpe...")
    res_msr = optimize_portfolio(mu, cov, n, objective="sharpe")
    w_msr   = res_msr.x

    # Min Variance
    print("  Solving Min Variance...")
    res_mv  = optimize_portfolio(mu, cov, n, objective="minvar")
    w_mv    = res_mv.x

    # Equal weight
    w_ew = np.ones(n) / n

    # Risk parity
    print("  Solving Risk Parity...")
    w_rp = risk_parity_weights(cov, n)

    def pack(w):
        r, v, s = portfolio_stats(w, mu, cov)
        return {"weights": w, "ret": r, "vol": v, "sharpe": s}

    results = {
        "max_sharpe":   pack(w_msr),
        "min_var":      pack(w_mv),
        "equal_weight": pack(w_ew),
        "risk_parity":  pack(w_rp),
    }

    print("\n  Strategy          Return    Vol     Sharpe")
    print("  " + "-" * 50)
    for name, r in results.items():
        print(f"  {name:<18} {r['ret']*100:>6.1f}%  {r['vol']*100:>5.1f}%  {r['sharpe']:>7.3f}")

    print("\n[GENERATING CHARTS]")
    plot_efficient_frontier(mu, cov, TICKERS, results, OUTPUT_DIR)
    plot_sharpe_explainer(results, OUTPUT_DIR)
    plot_weights(results, TICKERS, OUTPUT_DIR)
    plot_performance_comparison(prices, results, TICKERS, OUTPUT_DIR)
    plot_correlation_heatmap(returns_df, TICKERS, OUTPUT_DIR)

    # Save weights CSV
    weights_df = pd.DataFrame(
        {k: results[k]["weights"] for k in results},
        index=TICKERS
    )
    weights_df.to_csv(OUTPUT_DIR / "optimal_weights.csv")
    print(f"  ✓ outputs/optimal_weights.csv")

    return results, prices, returns_df


if __name__ == "__main__":
    run()
