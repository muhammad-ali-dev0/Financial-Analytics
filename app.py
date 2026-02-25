"""
app.py  ·  Capital Analytics — Executive Financial Dashboard
============================================================
Streamlit multi-page financial analytics application.

7 Pages:
  📊  Overview         — KPIs, asset universe, normalised prices
  🎯  Efficient Frontier — Interactive Markowitz optimizer
  ⚡  Sharpe Ratio     — Visual explainer + live calculator
  🔧  Portfolio Builder — Custom weight slider tool
  🎲  Monte Carlo      — Configurable risk simulation
  📈  Performance      — Cumulative returns + drawdown
  🛡  Risk Dashboard   — Correlation, VaR, risk decomposition

Run:
  pip install streamlit scipy matplotlib pandas numpy
  cd financial-analytics
  streamlit run app.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from src.market_data import (
    TICKERS, ASSETS, build_corr_matrix, generate_prices, compute_returns
)
from src.portfolio_optimizer import (
    portfolio_stats, optimize_portfolio, compute_efficient_frontier,
    random_portfolios, risk_parity_weights,
)
from src.monte_carlo import run_simulation, var_cvar


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Capital Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# DESIGN TOKENS
# ─────────────────────────────────────────────────────────────────────────────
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
ORANGE  = "#f97316"
TEXT    = "#e8ecf4"
MUTED   = "#4a5680"
MUTED2  = "#5a6e94"

ASSET_CLASSES = {
    "AAPL": "Tech",         "MSFT": "Tech",         "GOOGL": "Tech",
    "AMZN": "Tech",         "META": "Tech",
    "JPM":  "Financial",    "BAC":  "Financial",
    "XOM":  "Energy",       "CVX":  "Energy",
    "JNJ":  "Healthcare",   "PFE":  "Healthcare",
    "TLT":  "Fixed Income", "AGG":  "Fixed Income",
    "GLD":  "Alternatives", "VNQ":  "Alternatives",
}
CLASS_COLOR = {
    "Tech": BLUE, "Financial": GOLD, "Energy": ORANGE,
    "Healthcare": GREEN, "Fixed Income": SILVER, "Alternatives": PURPLE,
}

STRAT_KEYS   = ["max_sharpe", "min_var", "equal_weight", "risk_parity"]
STRAT_LABELS = ["Max Sharpe ★", "Min Variance", "Equal Weight", "Risk Parity"]
STRAT_COLORS = [GOLD, GREEN, SILVER, PURPLE]
STRAT_MAP    = dict(zip(STRAT_LABELS, STRAT_KEYS))

BM_WEIGHTS = np.array([
    0.20, 0.18, 0.10, 0.09, 0.07, 0.06, 0.04,
    0.04, 0.03, 0.04, 0.03, 0.04, 0.03, 0.03, 0.02
])
BM_WEIGHTS /= BM_WEIGHTS.sum()


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — dark editorial theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,700&family=DM+Mono:wght@300;400;500&display=swap');

html, body, [data-testid="stApp"] {{
    background: {BG} !important;
    color: {TEXT};
    font-family: 'DM Mono', monospace;
}}
[data-testid="stSidebar"] {{
    background: {SURFACE} !important;
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {{ color: {MUTED2} !important; }}
.block-container {{ padding-top: 1.8rem !important; max-width: 1380px; }}
#MainMenu, footer, header {{ visibility: hidden; }}

[data-testid="stMetric"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 1.1rem 1.3rem !important;
    transition: border-color .2s;
}}
[data-testid="stMetric"]:hover {{ border-color: #263060; }}
[data-testid="stMetricLabel"] {{
    color: {MUTED} !important;
    font-size: 0.58rem !important;
    letter-spacing: 2.5px;
    text-transform: uppercase;
}}
[data-testid="stMetricValue"] {{
    color: {TEXT} !important;
    font-family: 'Playfair Display', serif !important;
    font-size: 1.75rem !important;
    font-weight: 700 !important;
}}
[data-testid="stMetricDelta"] {{ font-size: 0.62rem !important; }}

[data-baseweb="tab-list"] {{
    background: transparent !important;
    border-bottom: 1px solid {BORDER};
    gap: 0;
}}
[data-baseweb="tab"] {{
    background: transparent !important;
    color: {MUTED} !important;
    font-size: 0.6rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-bottom: 2px solid transparent;
    padding: 0.65rem 1.3rem;
    font-family: 'DM Mono', monospace;
}}
[aria-selected="true"] {{
    color: {GOLD} !important;
    border-bottom-color: {GOLD} !important;
    background: transparent !important;
}}

.stButton > button {{
    background: transparent;
    border: 1px solid {GOLD};
    color: {GOLD};
    font-family: 'DM Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-radius: 3px;
    transition: all .2s;
}}
.stButton > button:hover {{ background: rgba(212,168,67,.1); }}

[data-testid="stSlider"] > div > div > div > div {{ background: {GOLD} !important; }}

[data-testid="stExpander"] {{ background: {CARD}; border: 1px solid {BORDER} !important; border-radius: 4px; }}
[data-testid="stExpander"] summary {{ color: {MUTED2} !important; font-size: 0.7rem; }}

.page-title {{
    font-family: 'Playfair Display', serif;
    font-size: clamp(1.8rem, 3vw, 2.5rem);
    font-weight: 900;
    color: {TEXT};
    letter-spacing: -1px;
    line-height: 1;
    margin-bottom: 0.3rem;
}}
.page-title em {{ color: {GOLD}; font-style: normal; }}
.page-sub {{
    font-size: 0.68rem;
    color: {MUTED2};
    margin-bottom: 1.5rem;
}}
.rule {{ border: none; border-top: 1px solid {BORDER}; margin: 1.5rem 0; }}
.insight-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.8rem;
}}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MATPLOTLIB FACTORY
# ─────────────────────────────────────────────────────────────────────────────
def mfig(w=12, h=6, rows=1, cols=1, **kw):
    fig, axes = plt.subplots(rows, cols, figsize=(w, h), **kw)
    fig.patch.set_facecolor(SURFACE)
    ax_list = list(np.array(axes).flat) if (rows * cols > 1) else [axes]
    for ax in ax_list:
        ax.set_facecolor(BG)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER)
    return fig, axes


def show(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED DATA
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Generating market data…")
def get_market_data():
    np.random.seed(42)
    corr    = build_corr_matrix()
    prices  = generate_prices(corr)
    returns = compute_returns(prices)
    return prices, returns


@st.cache_data(show_spinner="Optimising portfolios…")
def get_opt(_returns_df):
    mu  = _returns_df.mean().values * 252
    cov = _returns_df.cov().values  * 252
    n   = len(TICKERS)
    np.random.seed(42)

    def pack(w):
        r, v, s = portfolio_stats(w, mu, cov)
        return {"w": np.array(w), "ret": r, "vol": v, "sharpe": s}

    return {
        "max_sharpe":   pack(optimize_portfolio(mu, cov, n, "sharpe").x),
        "min_var":      pack(optimize_portfolio(mu, cov, n, "minvar").x),
        "equal_weight": pack(np.ones(n) / n),
        "risk_parity":  pack(risk_parity_weights(cov, n)),
    }, mu, cov


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="padding:1rem 0 0.5rem">
      <div style="font-family:'Playfair Display',serif;font-size:1.6rem;font-weight:900;
                  color:{GOLD};letter-spacing:-0.5px;line-height:1">Capital</div>
      <div style="font-family:'Playfair Display',serif;font-size:1.6rem;font-weight:900;
                  color:{TEXT};letter-spacing:-0.5px;line-height:1;margin-bottom:6px">Analytics</div>
      <div style="font-size:0.55rem;color:{MUTED};letter-spacing:3px;text-transform:uppercase">
        Portfolio Intelligence Suite
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    page = st.selectbox(
        "NAVIGATE",
        ["📊  Overview", "🎯  Efficient Frontier", "⚡  Sharpe Ratio",
         "🔧  Portfolio Builder", "🎲  Monte Carlo", "📈  Performance", "🛡  Risk Dashboard"],
    )

    st.markdown("---")
    st.markdown(f"<div style='font-size:0.58rem;color:{MUTED};letter-spacing:2px;text-transform:uppercase;margin-bottom:0.5rem'>Parameters</div>", unsafe_allow_html=True)

    rf_rate   = st.slider("Risk-Free Rate (%)", 0.0, 8.0, 5.0, 0.25) / 100
    port_size = st.number_input("Portfolio Size ($)", value=1_000_000, step=100_000, min_value=10_000)
    n_sims    = st.select_slider("Monte Carlo Paths", [1_000, 2_000, 5_000, 10_000], value=5_000)

    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:0.6rem;color:{MUTED};line-height:2.3">
    15 assets · 5 classes<br>
    1,260 trading days<br>
    2020–2024 synthetic data<br>
    scipy SLSQP optimizer<br>
    Correlated GBM (Monte Carlo)
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
prices, returns_df = get_market_data()
opt, mu, cov = get_opt(returns_df)

# Recompute Sharpe with sidebar rf_rate
for k in opt:
    r, v = opt[k]["ret"], opt[k]["vol"]
    opt[k]["sharpe"] = (r - rf_rate) / v if v > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def ann_stats():
    ar = returns_df.mean() * 252
    av = returns_df.std()  * np.sqrt(252)
    sh = (ar - rf_rate) / av
    return ar, av, sh


def cum_path(weights):
    return (1 + returns_df.values @ weights).cumprod()


def max_drawdown_pct(cum):
    rm = np.maximum.accumulate(cum)
    return float(((cum - rm) / rm).min() * 100)


def legend_kw():
    return dict(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊  Overview":
    st.markdown('<div class="page-title">Capital <em>Analytics</em></div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Executive portfolio intelligence · Markowitz optimisation · Monte Carlo risk · 15-asset universe</div>', unsafe_allow_html=True)

    msr = opt["max_sharpe"]
    c = st.columns(6)
    c[0].metric("Max Sharpe",     f"{msr['sharpe']:.2f}",   delta="vs S&P ~0.72")
    c[1].metric("Optimal Return", f"{msr['ret']*100:.1f}%", delta=f"+{(msr['ret']-0.11)*100:.1f}% vs benchmark")
    c[2].metric("Portfolio Vol",  f"{msr['vol']*100:.1f}%", delta="vs market ~15%", delta_color="inverse")
    c[3].metric("Asset Universe", "15 assets",               delta="5 classes")
    c[4].metric("Trading Days",   f"{len(returns_df):,}",   delta="5-year period")
    c[5].metric("Risk-Free Rate", f"{rf_rate*100:.2f}%",    delta="2024 T-bill proxy")

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    # Asset universe table
    ar, av, sh = ann_stats()
    rows = [{"Ticker": t, "Class": ASSET_CLASSES[t],
             "Ann. Return": f"{ar[t]*100:.1f}%", "Ann. Vol": f"{av[t]*100:.1f}%",
             "Sharpe": f"{sh[t]:.2f}",
             "Price Range": f"${prices[t].min():.0f}–${prices[t].max():.0f}"}
            for t in TICKERS]
    st.markdown(f"<div style='font-size:0.6rem;color:{MUTED};letter-spacing:2px;text-transform:uppercase;margin-bottom:0.6rem'>Asset Universe</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    # Price chart
    col_chart, col_leg = st.columns([3, 1])
    with col_chart:
        selected = st.multiselect("Normalised price chart (base = 100)",
                                  TICKERS, default=["AAPL", "MSFT", "TLT", "GLD", "META"])
    with col_leg:
        st.markdown("")
        for cls, clr in CLASS_COLOR.items():
            tks = [t for t in TICKERS if ASSET_CLASSES[t] == cls]
            st.markdown(f"<span style='color:{clr};font-size:0.65rem'>● {cls}</span> "
                        f"<span style='color:{MUTED};font-size:0.6rem'>{', '.join(tks)}</span>",
                        unsafe_allow_html=True)

    if selected:
        norm = prices / prices.iloc[0] * 100
        fig, ax = mfig(12, 5)
        for t in selected:
            ax.plot(norm.index, norm[t], linewidth=1.9, label=t,
                    color=CLASS_COLOR[ASSET_CLASSES[t]], alpha=0.92)
        ax.axhline(100, color=MUTED, linewidth=0.7, linestyle="--", alpha=0.4)
        ax.set_ylabel("Indexed Price (base = 100)")
        ax.set_title("5-Year Normalised Price Performance", color=TEXT, fontweight="bold")
        ax.legend(**legend_kw())
        fig.tight_layout()
        show(fig)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PAGE: EFFICIENT FRONTIER
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🎯  Efficient Frontier":
    st.markdown('<div class="page-title"><em>Efficient</em> Frontier</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Markowitz mean-variance optimisation · capital market line · all feasible portfolios</div>', unsafe_allow_html=True)

    opt_col, chart_col = st.columns([1, 4])
    with opt_col:
        show_cloud  = st.checkbox("Portfolio cloud",     value=True)
        show_assets = st.checkbox("Individual assets",   value=True)
        show_cml    = st.checkbox("Capital Market Line", value=True)
        n_rand = st.select_slider("Cloud size", [500, 1500, 3000, 5000], value=2000)

    with chart_col:
        fig, ax = mfig(13, 7)

        if show_cloud:
            rv, rr, rs = random_portfolios(mu, cov, len(TICKERS), n=n_rand)
            cmap = LinearSegmentedColormap.from_list("sq", [MUTED, SILVER, GOLD], N=256)
            sc   = ax.scatter(rv*100, rr*100, c=rs, cmap=cmap, s=5, alpha=0.5, zorder=2, linewidths=0)
            cb   = fig.colorbar(sc, ax=ax, pad=0.01, shrink=0.65)
            cb.set_label("Sharpe Ratio", color=MUTED, fontsize=8)
            cb.ax.yaxis.set_tick_params(color=MUTED, labelsize=7)
            plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED)
            cb.ax.set_facecolor(SURFACE)

        ef_v, ef_r = compute_efficient_frontier(mu, cov, len(TICKERS))
        ax.plot(ef_v*100, ef_r*100, color=GOLD, linewidth=3, zorder=5, label="Efficient Frontier")

        if show_cml:
            mv, mr = opt["max_sharpe"]["vol"], opt["max_sharpe"]["ret"]
            slope  = (mr - rf_rate) / mv
            cx = np.linspace(0, mv * 1.35, 60)
            ax.plot(cx*100, (rf_rate + slope*cx)*100, color=BLUE, linewidth=1.6,
                    linestyle="--", zorder=4, label="Capital Market Line", alpha=0.85)

        for key, label, color, sz in [
            ("max_sharpe",   "★ Max Sharpe",   GOLD,   210),
            ("min_var",      "▼ Min Variance",  GREEN,  170),
            ("equal_weight", "◆ Equal Weight",  SILVER, 150),
            ("risk_parity",  "● Risk Parity",   PURPLE, 150),
        ]:
            p = opt[key]
            ax.scatter(p["vol"]*100, p["ret"]*100, s=sz, color=color, zorder=8,
                       edgecolors="white", linewidths=0.8)
            ax.annotate(f"{label}\nSharpe {p['sharpe']:.2f}",
                        xy=(p["vol"]*100, p["ret"]*100),
                        xytext=(p["vol"]*100+1.3, p["ret"]*100+0.6),
                        fontsize=8.5, color=color, zorder=9,
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.9),
                        bbox=dict(boxstyle="round,pad=0.35", fc=CARD, ec=color, alpha=0.92))

        if show_assets:
            for i, t in enumerate(TICKERS):
                v, r = float(np.sqrt(cov[i, i])), float(mu[i])
                c = CLASS_COLOR[ASSET_CLASSES[t]]
                ax.scatter(v*100, r*100, s=38, color=c, zorder=6, alpha=0.8, marker="D")
                ax.text(v*100+0.18, r*100, t, fontsize=7.5, color=c, alpha=0.9)

        ax.axhline(rf_rate*100, color=MUTED, linewidth=0.8, linestyle=":", alpha=0.5)
        ax.text(0.4, rf_rate*100+0.12, f"Risk-Free ({rf_rate*100:.1f}%)", color=MUTED, fontsize=8)
        ax.set_xlabel("Annualised Volatility (%)")
        ax.set_ylabel("Annualised Return (%)")
        ax.set_title("Efficient Frontier — Mean-Variance Optimisation\n"
                     "15 assets across Equities, Fixed Income & Alternatives",
                     color=TEXT, fontweight="bold", pad=14)
        ax.legend(**legend_kw(), loc="lower right")
        fig.tight_layout()
        show(fig)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    cols = st.columns(4)
    for col, (label, key, color) in zip(cols, zip(STRAT_LABELS, STRAT_KEYS, STRAT_COLORS)):
        p = opt[key]
        with col:
            st.markdown(f"<span style='color:{color};font-size:0.68rem;font-weight:600'>{label}</span>",
                        unsafe_allow_html=True)
            st.metric("Return",     f"{p['ret']*100:.1f}%")
            st.metric("Volatility", f"{p['vol']*100:.1f}%")
            st.metric("Sharpe",     f"{p['sharpe']:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# ██  PAGE: SHARPE RATIO
# ─────────────────────────────────────────────────────────────────────────────
elif page == "⚡  Sharpe Ratio":
    st.markdown('<div class="page-title">The <em>Sharpe Ratio</em></div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">The gold standard of risk-adjusted return — explained visually</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="insight-card">
      <div style="font-size:0.58rem;color:{MUTED};letter-spacing:2px;text-transform:uppercase;margin-bottom:0.7rem">The Formula</div>
      <div style="font-family:'Playfair Display',serif;font-size:1.3rem;color:{GOLD};margin-bottom:0.9rem">
        Sharpe &nbsp;=&nbsp; (Portfolio Return &minus; Risk-Free Rate) &divide; Volatility
      </div>
      <div style="font-size:0.7rem;color:{MUTED2};line-height:2.1">
        <strong style="color:{TEXT}">Plain English:</strong> how much extra return do you earn for every 1% of
        volatility you accept?<br>
        A Sharpe of <span style="color:{GREEN}">1.0</span> = 1% vol earns 1% excess return.
        A Sharpe of <span style="color:{GOLD}">2.0</span> earns twice as much — far more efficient.<br>
        <strong style="color:{TEXT}">Why it beats raw returns:</strong> 20% with 30% vol (Sharpe 0.50) is
        <em>objectively worse</em> than 12% with 7% vol (Sharpe 1.00).
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Sharpe scale
    scale_items = [
        ("< 0",  "Destroys value",    RED,    "Worse than holding cash"),
        ("0–1",  "Suboptimal",        SILVER, "Risk not adequately rewarded"),
        ("1–2",  "Good ✓",            GREEN,  "Institutional quality"),
        ("2–3",  "Excellent ★",       GOLD,   "Top-tier funds aim here"),
        ("> 3",  "Elite ★★",          GOLD,   "Extremely rare in practice"),
    ]
    sc_cols = st.columns(5)
    for col, (val, label, color, desc) in zip(sc_cols, scale_items):
        with col:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,.02);border:1px solid {color}40;
                        border-radius:4px;padding:1rem;text-align:center;height:108px">
              <div style="font-family:'Playfair Display',serif;font-size:1.5rem;
                          font-weight:700;color:{color};margin-bottom:4px">{val}</div>
              <div style="font-size:0.68rem;color:{color};margin-bottom:4px">{label}</div>
              <div style="font-size:0.6rem;color:{MUTED}">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")

    # Slope chart + bar chart
    left, right = st.columns([3, 2])
    all_ports = {
        "Max Sharpe":    (opt["max_sharpe"]["ret"],   opt["max_sharpe"]["vol"],   GOLD),
        "Min Variance":  (opt["min_var"]["ret"],      opt["min_var"]["vol"],      GREEN),
        "Equal Weight":  (opt["equal_weight"]["ret"], opt["equal_weight"]["vol"], SILVER),
        "Risk Parity":   (opt["risk_parity"]["ret"],  opt["risk_parity"]["vol"],  PURPLE),
        "S&P 500 Proxy": (0.11, 0.15, RED),
    }

    with left:
        fig, ax = mfig(9, 5)
        for name, (r, v, c) in all_ports.items():
            s = (r - rf_rate) / v
            ax.plot([0, v*100], [rf_rate*100, r*100], color=c, linewidth=2, alpha=0.75)
            ax.scatter(v*100, r*100, s=130, color=c, zorder=5,
                       edgecolors="white", linewidths=0.7,
                       label=f"{name}  (Sharpe {s:.2f})")
        ax.scatter(0, rf_rate*100, s=80, color=TEXT, zorder=6, marker="*")
        ax.text(0.2, rf_rate*100+0.25, f"Risk-Free ({rf_rate*100:.1f}%)", color=MUTED, fontsize=8)
        ax.set_xlabel("Volatility (%)")
        ax.set_ylabel("Return (%)")
        ax.set_title("Sharpe = slope of line from risk-free rate\nSteeper = better risk-adjusted return",
                     color=TEXT, fontweight="bold")
        ax.legend(**legend_kw())
        fig.tight_layout()
        show(fig)

    with right:
        st.markdown(f"<div style='font-size:0.6rem;color:{MUTED};letter-spacing:2px;text-transform:uppercase;margin-bottom:1rem'>Strategy Ranking</div>", unsafe_allow_html=True)
        for name, (r, v, c) in all_ports.items():
            s     = (r - rf_rate) / v
            bar_w = min(int(max(s, 0) / 3.0 * 100), 100)
            st.markdown(f"""
            <div style="margin-bottom:1.1rem">
              <div style="font-size:0.65rem;color:{c};margin-bottom:4px">{name}</div>
              <div style="background:{BORDER};border-radius:2px;height:6px;margin-bottom:4px">
                <div style="width:{bar_w}%;background:{c};height:100%;border-radius:2px"></div>
              </div>
              <span style="font-size:0.78rem;color:{TEXT};font-weight:600">{s:.3f}</span>
            </div>
            """, unsafe_allow_html=True)

    # Live calculator
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.6rem;color:{MUTED};letter-spacing:2px;text-transform:uppercase;margin-bottom:1rem'>Live Calculator</div>", unsafe_allow_html=True)
    cc = st.columns(3)
    calc_ret = cc[0].slider("Portfolio Return (%)", 0.0, 35.0, 15.0, 0.5)
    calc_vol = cc[1].slider("Portfolio Volatility (%)", 1.0, 45.0, 10.0, 0.5)
    calc_rf  = cc[2].slider("Risk-Free Rate (%)", 0.0, 8.0, rf_rate * 100, 0.25)

    s_calc = (calc_ret - calc_rf) / calc_vol
    if   s_calc < 0: grade, gcol = "Destroys value",       RED
    elif s_calc < 1: grade, gcol = "Suboptimal",           SILVER
    elif s_calc < 2: grade, gcol = "Good — institutional", GREEN
    elif s_calc < 3: grade, gcol = "Excellent",            GOLD
    else:            grade, gcol = "Elite",                 GOLD

    kc = st.columns(4)
    kc[0].metric("Sharpe Ratio",  f"{s_calc:.3f}")
    kc[1].metric("Excess Return", f"{calc_ret - calc_rf:.1f}%")
    kc[2].metric("Return / Vol",  f"{calc_ret / calc_vol:.2f}×")
    kc[3].metric("Grade",         grade)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PAGE: PORTFOLIO BUILDER
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔧  Portfolio Builder":
    st.markdown('<div class="page-title">Portfolio <em>Builder</em></div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Drag sliders to build a custom allocation. Weights auto-normalise to 100%.</div>', unsafe_allow_html=True)

    slider_col, result_col = st.columns([1, 2])

    with slider_col:
        st.markdown(f"<div style='font-size:0.6rem;color:{MUTED};letter-spacing:2px;text-transform:uppercase;margin-bottom:0.8rem'>Asset Weights</div>", unsafe_allow_html=True)
        raw = {}
        for t in TICKERS:
            default_w = float(opt["max_sharpe"]["w"][TICKERS.index(t)]) * 100
            raw[t] = st.slider(f"{t} · {ASSET_CLASSES[t]}",
                               0.0, 100.0, round(default_w, 1), 0.5, key=f"pb_{t}")
        total_raw = sum(raw.values())
        norm_w = {t: v / total_raw for t, v in raw.items()} if total_raw > 0 \
                 else {t: 1/len(TICKERS) for t in TICKERS}
        st.markdown(f"<div style='font-size:0.65rem;color:{MUTED2};margin-top:0.5rem'>Raw sum: {total_raw:.1f}% → normalised to 100%</div>", unsafe_allow_html=True)

    with result_col:
        w_arr = np.array([norm_w[t] for t in TICKERS])
        r, v, _ = portfolio_stats(w_arr, mu, cov)
        s = (r - rf_rate) / v if v > 0 else 0.0
        msr = opt["max_sharpe"]

        mc = st.columns(3)
        mc[0].metric("Return",     f"{r*100:.2f}%", delta=f"{(r-msr['ret'])*100:+.1f}% vs Max Sharpe")
        mc[1].metric("Volatility", f"{v*100:.2f}%", delta=f"{(v-msr['vol'])*100:+.1f}%", delta_color="inverse")
        mc[2].metric("Sharpe",     f"{s:.3f}",       delta=f"{s-msr['sharpe']:+.3f} vs Max Sharpe")

        st.markdown("")

        # Pie charts
        fig, (ax1, ax2) = mfig(12, 5, 1, 2)
        def draw_pie(ax, w_dict, title, subtitle=""):
            pairs = [(t, w) for t, w in w_dict.items() if w > 0.004]
            ax.pie([p[1] for p in pairs],
                   labels=[p[0] for p in pairs],
                   colors=[CLASS_COLOR[ASSET_CLASSES[p[0]]] for p in pairs],
                   autopct=lambda p: f"{p:.1f}%" if p > 4 else "",
                   startangle=90,
                   wedgeprops={"edgecolor": BG, "linewidth": 1.5},
                   textprops={"color": MUTED, "fontsize": 8})
            ax.set_title(f"{title}\n{subtitle}", color=TEXT, fontsize=9, fontweight="bold")

        draw_pie(ax1, norm_w, "Your Portfolio", f"Sharpe {s:.2f}")
        draw_pie(ax2, dict(zip(TICKERS, msr["w"])), "Max Sharpe Reference", f"Sharpe {msr['sharpe']:.2f}")
        fig.tight_layout()
        show(fig)

        # Comparison table
        rows = [{"Strategy": "▶ Your Portfolio",
                 "Return": f"{r*100:.1f}%", "Vol": f"{v*100:.1f}%", "Sharpe": f"{s:.3f}"}]
        for lbl, key, c_color in zip(STRAT_LABELS, STRAT_KEYS, STRAT_COLORS):
            p = opt[key]
            rows.append({"Strategy": lbl, "Return": f"{p['ret']*100:.1f}%",
                          "Vol": f"{p['vol']*100:.1f}%", "Sharpe": f"{p['sharpe']:.3f}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PAGE: MONTE CARLO
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🎲  Monte Carlo":
    st.markdown('<div class="page-title"><em>Monte Carlo</em> Simulation</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Simulate thousands of portfolio futures · Value at Risk · probability distributions</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    strat_sel   = c1.selectbox("Portfolio Strategy", STRAT_LABELS)
    horizon_sel = c2.selectbox("Time Horizon", ["1 Year", "3 Years", "5 Years"])
    conf_pct    = c3.slider("VaR Confidence (%)", 90, 99, 95)

    horizon_days  = {"1 Year": 252, "3 Years": 756, "5 Years": 1260}
    horizon_color = {"1 Year": GREEN, "3 Years": GOLD, "5 Years": PURPLE}

    wts    = opt[STRAT_MAP[strat_sel]]["w"]
    n_days = horizon_days[horizon_sel]
    color  = horizon_color[horizon_sel]
    mu_d   = returns_df.mean().values
    cov_d  = returns_df.cov().values

    with st.spinner(f"Running {n_sims:,} simulations…"):
        terminal, paths = run_simulation(wts, mu_d, cov_d, n_days, n_sims=n_sims)

    # Scale from $1M base to user's portfolio size
    scale      = port_size / 1_000_000
    terminal_s = terminal * scale
    paths_s    = paths    * scale
    var_v, cvar_v = var_cvar(terminal, conf_pct / 100)
    var_s, cvar_s = var_v * scale, cvar_v * scale
    p_loss   = (terminal < 1_000_000).mean() * 100
    p_double = (terminal > 2_000_000).mean() * 100
    med_s    = float(np.median(terminal_s))

    k = st.columns(5)
    k[0].metric("Median Outcome", f"${med_s/1e6:.2f}M",   delta=f"{(med_s/port_size-1)*100:+.0f}%")
    k[1].metric(f"VaR {conf_pct}%",  f"${var_s/1e3:.0f}K")
    k[2].metric(f"CVaR {conf_pct}%", f"${cvar_s/1e3:.0f}K")
    k[3].metric("P(Loss)",            f"{p_loss:.1f}%",   delta_color="inverse")
    k[4].metric("P(Double)",          f"{p_double:.1f}%")

    st.markdown("")

    fig, (ax1, ax2) = mfig(14, 5.5, 1, 2)
    days = np.arange(1, n_days + 1)
    step = max(1, n_sims // 250)

    # Fan chart
    for path in paths_s[::step]:
        ax1.plot(days, path / 1e6, color=color, alpha=0.025, linewidth=0.5)
    p5_  = np.percentile(paths_s, 5,  axis=0) / 1e6
    p25_ = np.percentile(paths_s, 25, axis=0) / 1e6
    p50_ = np.percentile(paths_s, 50, axis=0) / 1e6
    p75_ = np.percentile(paths_s, 75, axis=0) / 1e6
    p95_ = np.percentile(paths_s, 95, axis=0) / 1e6
    ax1.fill_between(days, p5_,  p95_, alpha=0.10, color=color)
    ax1.fill_between(days, p25_, p75_, alpha=0.22, color=color)
    ax1.plot(days, p50_, color=color, linewidth=2.5, label="Median", zorder=4)
    ax1.plot(days, p95_, color=color, linewidth=1.0, linestyle=":", alpha=0.75, label="95th pct")
    ax1.plot(days, p5_,  color=RED,   linewidth=1.0, linestyle=":", alpha=0.75, label="5th pct")
    ax1.axhline(port_size / 1e6, color=MUTED, linewidth=0.9, linestyle="--", label="Start")
    ax1.set_xlabel("Trading Days")
    ax1.set_ylabel("Portfolio Value ($M)")
    ax1.set_title(f"{strat_sel}  ·  {horizon_sel}  ·  {n_sims:,} paths", color=TEXT, fontweight="bold")
    ax1.legend(**legend_kw())

    # Terminal distribution
    term_m  = terminal_s / 1e6
    start_m = port_size  / 1e6
    cnts, bins, patches = ax2.hist(term_m, bins=60, color=color, alpha=0.75, edgecolor=BG, linewidth=0.3)
    for patch, bl in zip(patches, bins[:-1]):
        if bl < start_m:
            patch.set_facecolor(RED)
            patch.set_alpha(0.55)
    ax2.axvline(start_m, color=TEXT, linewidth=1.4, linestyle="--", label=f"Start ${start_m:.1f}M")
    ax2.axvline((port_size - var_s) / 1e6, color=RED, linewidth=1.6, label=f"VaR {conf_pct}%")
    ax2.set_xlabel("Terminal Wealth ($M)")
    ax2.set_ylabel("Frequency")
    ax2.set_title(f"Terminal Wealth Distribution\nP(Loss) = {p_loss:.1f}%   P(2×) = {p_double:.1f}%",
                  color=TEXT, fontweight="bold")
    ax2.legend(**legend_kw())

    fig.tight_layout(pad=2)
    show(fig)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    pct_rows = []
    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        val = float(np.percentile(terminal_s, p))
        pct_rows.append({"Percentile": f"P{p}",
                          "Scenario":   "Bear" if p <= 10 else ("Bull" if p >= 90 else "Base"),
                          "Value":      f"${val/1e6:.3f}M",
                          "Return":     f"{(val/port_size - 1)*100:+.1f}%"})
    st.dataframe(pd.DataFrame(pct_rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PAGE: PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈  Performance":
    st.markdown('<div class="page-title">Portfolio <em>Performance</em></div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">5-year cumulative returns · drawdown profile · attribution scorecard</div>', unsafe_allow_html=True)

    all_strats = {lbl: (opt[key]["w"], col)
                  for lbl, key, col in zip(STRAT_LABELS, STRAT_KEYS, STRAT_COLORS)}
    all_strats["S&P 500 Proxy"] = (BM_WEIGHTS, RED)

    selected_strats = st.multiselect(
        "Select strategies to display",
        list(all_strats.keys()),
        default=["Max Sharpe ★", "S&P 500 Proxy"],
    )

    fig, (ax_top, ax_bot) = mfig(13, 9.5, 2, 1, gridspec_kw={"height_ratios": [2.2, 1]})
    perf_rows   = []
    msr_dd_data = None

    for name, (w, c) in all_strats.items():
        daily  = returns_df.values @ w
        cum    = (1 + daily).cumprod()
        tot_r  = (cum[-1] - 1) * 100
        ann_r  = ((cum[-1]) ** (252 / len(cum)) - 1) * 100
        ann_v  = daily.std() * np.sqrt(252) * 100
        shrp   = (ann_r / 100 - rf_rate) / (ann_v / 100) if ann_v > 0 else 0
        rm     = np.maximum.accumulate(cum)
        dd     = (cum - rm) / rm * 100
        mdd    = dd.min()
        calmar = ann_r / abs(mdd) if mdd != 0 else 0

        perf_rows.append({"Strategy": name, "Total Return": f"{tot_r:+.1f}%",
                           "Ann. Return": f"{ann_r:.1f}%", "Ann. Vol": f"{ann_v:.1f}%",
                           "Sharpe": f"{shrp:.2f}", "Max Drawdown": f"{mdd:.1f}%",
                           "Calmar": f"{calmar:.2f}"})

        if name in selected_strats:
            ax_top.plot(returns_df.index, (cum - 1)*100, color=c, linewidth=2.1,
                        label=f"{name}  ({tot_r:+.0f}%)", zorder=4)
        if name == "Max Sharpe ★":
            msr_dd_data = (returns_df.index, dd, c)

    ax_top.axhline(0, color=MUTED, linewidth=0.7, alpha=0.45)
    ax_top.set_ylabel("Cumulative Return (%)")
    ax_top.set_title("5-Year Cumulative Performance vs S&P 500 Benchmark", color=TEXT, fontweight="bold")
    ax_top.legend(**legend_kw())

    if msr_dd_data:
        idx, dd_vals, c = msr_dd_data
        ax_bot.fill_between(idx, dd_vals, 0, alpha=0.55, color=c)
        ax_bot.plot(idx, dd_vals, color=c, linewidth=1.2)
    ax_bot.axhline(0, color=MUTED, linewidth=0.7)
    ax_bot.set_ylabel("Drawdown (%)  [Max Sharpe ★]")
    ax_bot.set_xlabel("Date")
    ax_bot.set_title("Drawdown Profile", color=TEXT, fontsize=10)

    for ax in (ax_top, ax_bot):
        ax.tick_params(colors=MUTED)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER)
    fig.tight_layout(pad=2)
    show(fig)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PAGE: RISK DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🛡  Risk Dashboard":
    st.markdown('<div class="page-title"><em>Risk</em> Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Correlation structure · Value at Risk sensitivity · risk contribution decomposition</div>', unsafe_allow_html=True)

    tab_corr, tab_var, tab_decomp = st.tabs(["Correlation Matrix", "VaR Analysis", "Risk Decomposition"])

    # ── Correlation ───────────────────────────────────────────────────────────
    with tab_corr:
        corr = returns_df.corr()
        fig, ax = mfig(11, 8.5)
        cmap = LinearSegmentedColormap.from_list("rg", [RED, BG, GREEN], N=256)
        im   = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        cb   = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
        cb.set_label("Pearson Correlation", color=MUTED, fontsize=9)
        cb.ax.yaxis.set_tick_params(color=MUTED, labelsize=8)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED)
        cb.ax.set_facecolor(SURFACE)
        n = len(TICKERS)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(TICKERS, rotation=45, ha="right", fontsize=9, color=MUTED)
        ax.set_yticklabels(TICKERS, fontsize=9, color=MUTED)
        for i in range(n):
            for j in range(n):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color=BG if abs(v) > 0.5 else TEXT,
                        fontweight="bold" if abs(v) > 0.7 else "normal")
        ax.set_title("Asset Correlation Matrix — Diversification Map", color=TEXT, fontweight="bold")
        fig.tight_layout()
        show(fig)

        with st.expander("Interpretation guide"):
            st.markdown("""
- **Green (ρ > 0.7)** — assets move together; little diversification benefit from pairing them
- **Near zero (ρ ≈ 0)** — uncorrelated; combining reduces variance without sacrificing return (GLD is the prime example)
- **Red (ρ < 0)** — natural hedge; TLT/AGG vs equities during market stress
- **Key insight:** bond allocation (TLT, AGG) carries negative correlation to equities — the engine of a 60/40 portfolio
            """)

    # ── VaR Analysis ─────────────────────────────────────────────────────────
    with tab_var:
        strat_sel_v = st.selectbox("Strategy", STRAT_LABELS, key="var_strat")
        w_v  = opt[STRAT_MAP[strat_sel_v]]["w"]
        mu_d = returns_df.mean().values
        cov_d= returns_df.cov().values

        with st.spinner("Computing VaR curve…"):
            t1y, _ = run_simulation(w_v, mu_d, cov_d, 252, n_sims=3000)

        scale_v = port_size / 1_000_000
        confidences = np.arange(0.80, 0.999, 0.005)
        vars_plot   = [np.percentile(port_size - t1y * scale_v, c * 100) / 1e3
                       for c in confidences]

        fig, (ax1, ax2) = mfig(13, 5.5, 1, 2)

        ax1.fill_between(confidences * 100, vars_plot, alpha=0.2, color=RED)
        ax1.plot(confidences * 100, vars_plot, color=RED, linewidth=2.2)
        for c_line, c_color, c_lbl in [(95, GOLD, "95% — industry"), (99, PURPLE, "99% — regulatory")]:
            ax1.axvline(c_line, color=c_color, linewidth=1.5, linestyle="--", label=c_lbl)
            v_at = np.percentile(port_size - t1y * scale_v, c_line) / 1e3
            ax1.annotate(f"${v_at:.0f}K", xy=(c_line, v_at), xytext=(c_line - 4.5, v_at + 12),
                         color=c_color, fontsize=9,
                         arrowprops=dict(arrowstyle="->", color=c_color, lw=0.8))
        ax1.set_xlabel("Confidence Level (%)")
        ax1.set_ylabel("Value at Risk ($K) — 1-Year Horizon")
        ax1.set_title("VaR Sensitivity to Confidence Level", color=TEXT, fontweight="bold")
        ax1.legend(**legend_kw())

        # P(Loss) vs horizon
        horizons_d = [21, 63, 126, 252, 504, 756, 1260]
        h_labels   = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y"]
        for lbl_loop, key_loop, sc in [("Max Sharpe ★", "max_sharpe", GOLD),
                                        ("Min Variance",  "min_var",    GREEN),
                                        ("Equal Weight",  "equal_weight", SILVER)]:
            ploss = []
            for nd in horizons_d:
                t_tmp, _ = run_simulation(opt[key_loop]["w"], mu_d, cov_d, nd, n_sims=800)
                ploss.append((t_tmp < 1_000_000).mean() * 100)
            ax2.plot(h_labels, ploss, color=sc, linewidth=2, marker="o", markersize=6, label=lbl_loop)
        ax2.set_xlabel("Investment Horizon")
        ax2.set_ylabel("P(Loss) (%)")
        ax2.set_title("Probability of Loss vs Time Horizon\n\"Time in market reduces downside risk\"",
                      color=TEXT, fontweight="bold")
        ax2.legend(**legend_kw())
        ax2.set_ylim([0, 60])

        for ax in (ax1, ax2):
            ax.tick_params(colors=MUTED)
            for sp in ax.spines.values():
                sp.set_edgecolor(BORDER)
        fig.tight_layout(pad=2)
        show(fig)

    # ── Risk Decomposition ────────────────────────────────────────────────────
    with tab_decomp:
        strat_sel_d = st.selectbox("Strategy", STRAT_LABELS, key="decomp_strat")
        w_d     = opt[STRAT_MAP[strat_sel_d]]["w"]
        cov_ann = returns_df.cov().values * 252
        pv_d    = float(np.sqrt(w_d @ cov_ann @ w_d))
        mrc     = cov_ann @ w_d / pv_d
        trc     = w_d * mrc
        trc_pct = trc / trc.sum() * 100

        rc_df = pd.DataFrame({
            "Asset":               TICKERS,
            "Class":               [ASSET_CLASSES[t] for t in TICKERS],
            "Weight %":            (w_d * 100).round(2),
            "Risk Contribution %": trc_pct.round(2),
            "Marginal Risk":       mrc.round(5),
        }).sort_values("Risk Contribution %", ascending=False).reset_index(drop=True)

        fig, (ax_bar, ax_scat) = mfig(13, 5, 1, 2)

        rc_colors = [CLASS_COLOR[ASSET_CLASSES[t]] for t in rc_df["Asset"]]
        ax_bar.barh(rc_df["Asset"][::-1], rc_df["Risk Contribution %"][::-1],
                    color=rc_colors[::-1], edgecolor=BG, linewidth=0.3)
        ax_bar.set_xlabel("Risk Contribution (%)")
        ax_bar.set_title(f"Risk Decomposition — {strat_sel_d}\nEach bar = % of total portfolio risk",
                         color=TEXT, fontweight="bold")

        for _, row in rc_df.iterrows():
            c = CLASS_COLOR[row["Class"]]
            ax_scat.scatter(row["Weight %"], row["Risk Contribution %"],
                            s=90, color=c, zorder=4, edgecolors="white", linewidths=0.6)
            ax_scat.text(row["Weight %"] + 0.3, row["Risk Contribution %"],
                         row["Asset"], fontsize=7.5, color=c)
        mx = max(rc_df["Weight %"].max(), rc_df["Risk Contribution %"].max()) * 1.1
        ax_scat.plot([0, mx], [0, mx], color=MUTED, linewidth=0.9,
                     linestyle="--", alpha=0.5, label="Equal (risk parity ideal)")
        ax_scat.set_xlabel("Weight (%)")
        ax_scat.set_ylabel("Risk Contribution (%)")
        ax_scat.set_title("Weight vs Risk Contribution\nAbove diagonal = disproportionate risk",
                          color=TEXT, fontweight="bold")
        ax_scat.legend(**legend_kw())

        for ax in (ax_bar, ax_scat):
            ax.tick_params(colors=MUTED)
            for sp in ax.spines.values():
                sp.set_edgecolor(BORDER)
        fig.tight_layout(pad=2)
        show(fig)

        st.markdown("")
        st.dataframe(rc_df, use_container_width=True, hide_index=True)

        with st.expander("What is risk decomposition?"):
            st.markdown("""
**Marginal Risk Contribution (MRC):** How much does adding 1% more of this asset increase total portfolio volatility?

**Total Risk Contribution (TRC):** MRC × current weight — the actual % of portfolio risk this asset accounts for.

**Scatter plot:** Assets above the diagonal contribute more risk than their weight suggests — they are over-leveraged from a risk standpoint. A true Risk Parity portfolio forces all assets onto the diagonal.
            """)
