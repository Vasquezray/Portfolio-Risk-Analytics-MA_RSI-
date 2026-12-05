"""
Tickerlab — a brokerage-style Streamlit dashboard.

Page 1 (Stocks)    : built from MA_RSI.ipynb
                     price chart, MA5/20/50/100, golden & death crosses, Wilder RSI(14)
Page 2 (Portfolio) : built from Portfolio_Analytics_Risk_Google_Colab_Lecture.ipynb
                     equal-weight / min-vol / max-Sharpe portfolios, efficient frontier,
                     correlations, Sharpe, Sortino, VaR, ES, drawdowns, out-of-sample test

Run with:  streamlit run app.py
Educational use only. Not investment advice.
"""

from __future__ import annotations

import html
from datetime import date
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

# --------------------------------------------------------------------------------------
# Page config & theme
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Tickerlab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

GREEN = "#00C805"
RED = "#FF5000"
BG = "#000000"
CARD = "#0B0D0F"
BORDER = "#1E2124"
GRID = "#16191C"
TEXT = "#FFFFFF"
MUTED = "#8C8F93"

MA_COLORS = {"MA5": "#8E8E93", "MA20": "#5AC8FA", "MA50": "#FFCC00", "MA100": "#BF5AF2"}
STRATEGY_COLORS = {
    "Equal weight": "#5AC8FA",
    "Minimum volatility": "#FFCC00",
    "Maximum Sharpe": GREEN,
}
TRADING_DAYS = 252

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="css"], button, input, textarea {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}}
.stApp {{ background: {BG}; color: {TEXT}; }}
[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stSidebarCollapsedControl"] {{ display: none !important; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1280px; }}
hr {{ border-color: {BORDER} !important; margin: 1.2rem 0 !important; }}

.brand {{ font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; padding-top: 0.35rem; }}
.brand .dot {{ display:inline-block; width:.62rem; height:.62rem; border-radius:50%;
              background:{GREEN}; margin-right:.45rem; transform: translateY(-1px); }}

.eyebrow {{ color:{MUTED}; font-size:.85rem; font-weight:500; letter-spacing:.02em; }}
.name {{ font-size: 1.9rem; font-weight: 600; letter-spacing:-0.02em; margin: .1rem 0 0; }}
.price {{ font-size: 2.6rem; font-weight: 600; letter-spacing:-0.03em; line-height:1.15; }}
.change {{ font-size: .98rem; font-weight: 500; margin-top: .15rem; }}
.change .muted {{ color:{MUTED}; font-weight:400; margin-left:.35rem; }}

.section {{ font-size: 1.3rem; font-weight: 600; letter-spacing:-0.01em; margin: .2rem 0 .8rem; }}
.subtle {{ color:{MUTED}; font-size:.86rem; }}

.stat-grid {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 1.1rem 1.5rem; }}
.stat-grid.six {{ grid-template-columns: repeat(6, minmax(0,1fr)); }}
.stat-label {{ color:{MUTED}; font-size:.8rem; margin-bottom:.2rem; }}
.stat-value {{ font-size:1.02rem; font-weight:600; }}

.card {{ border:1px solid {BORDER}; border-radius:14px; padding: 1rem 1.1rem; background:{CARD}; }}
.card-title {{ font-weight:600; font-size:1rem; padding-bottom:.6rem; border-bottom:1px solid {BORDER};
               margin-bottom:.25rem; }}

a.wl-row {{ display:grid; grid-template-columns: 1fr 84px 82px; align-items:center; gap:.5rem;
           padding:.62rem 0; border-bottom:1px solid {BORDER}; text-decoration:none !important; color:{TEXT} !important; }}
a.wl-row:last-child {{ border-bottom:none; }}
a.wl-row:hover {{ background: #111417; }}
.wl-sym {{ font-weight:600; font-size:.92rem; }}
.wl-price {{ color:{MUTED}; font-size:.78rem; }}
.wl-pill {{ border-radius:6px; padding:.32rem .4rem; font-size:.8rem; font-weight:600;
           text-align:center; color:#000; }}
.wl-row.active .wl-sym {{ color:{GREEN}; }}

.alloc-row {{ padding:.5rem 0; border-bottom:1px solid {BORDER}; }}
.alloc-row:last-child {{ border-bottom:none; }}
.alloc-top {{ display:flex; justify-content:space-between; font-size:.9rem; }}
.alloc-bar {{ height:4px; border-radius:4px; background:{BORDER}; margin-top:.35rem; overflow:hidden; }}
.alloc-fill {{ height:100%; border-radius:4px; }}

.badge {{ display:inline-block; padding:.15rem .55rem; border-radius:999px; font-size:.78rem; font-weight:600; }}

.signal-row {{ display:flex; justify-content:space-between; padding:.55rem 0;
              border-bottom:1px solid {BORDER}; font-size:.92rem; }}
.signal-row:last-child {{ border-bottom:none; }}

.disclaimer {{ color:{MUTED}; font-size:.75rem; margin-top:2.5rem; line-height:1.5; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: .6rem 0; font-weight:600; color:{MUTED}; }}
.stTabs [aria-selected="true"] {{ color:{TEXT} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{GREEN} !important; }}

/* inputs */
[data-baseweb="input"], [data-baseweb="base-input"] {{ background:#111417 !important; border-radius:10px !important; }}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


def tone(value: float) -> str:
    return GREEN if value >= 0 else RED


def money(x: float, decimals: int = 2) -> str:
    return f"${x:,.{decimals}f}"


def signed_money(x: float) -> str:
    return f"{'+' if x >= 0 else '−'}${abs(x):,.2f}"


def signed_pct(x: float) -> str:
    return f"{'+' if x >= 0 else '−'}{abs(x) * 100:,.2f}%"


def human_volume(v: float) -> str:
    if v is None or np.isnan(v):
        return "—"
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= size:
            return f"{v / size:.2f}{unit}"
    return f"{v:,.0f}"


def style_fig(fig: go.Figure, height: int, axes: bool = False, legend: bool = False,
              hover: str = "x unified") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT, size=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=MUTED, size=11)),
        hovermode=hover,
        hoverlabel=dict(bgcolor="#1E2124", bordercolor="#1E2124", font=dict(color=TEXT)),
    )
    axis = dict(showgrid=axes, gridcolor=GRID, zeroline=False, showline=False,
                showticklabels=axes, tickfont=dict(color=MUTED, size=11))
    fig.update_xaxes(**axis, showspikes=True, spikemode="across", spikesnap="cursor",
                     spikecolor=MUTED, spikethickness=1, spikedash="solid")
    fig.update_yaxes(**axis)
    return fig


def sparkline_svg(values: np.ndarray, color: str, w: int = 84, h: int = 30) -> str:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    span = hi - lo if hi > lo else 1.0
    xs = np.linspace(1, w - 1, len(v))
    ys = h - 2 - (v - lo) / span * (h - 4)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    base_y = ys[0]
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<line x1="0" x2="{w}" y1="{base_y:.1f}" y2="{base_y:.1f}" stroke="{MUTED}" '
        f'stroke-width="0.8" stroke-dasharray="1.5 2.5"/>'
        f'<polyline fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round" points="{pts}"/>'
        f"</svg>"
    )


def stat_grid(items: list[tuple[str, str]], cols: int = 4) -> None:
    cls = "stat-grid six" if cols == 6 else "stat-grid"
    cells = "".join(
        f'<div><div class="stat-label">{html.escape(k)}</div><div class="stat-value">{v}</div></div>'
        for k, v in items
    )
    st.markdown(f'<div class="{cls}">{cells}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Data loading (cached)
# --------------------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_history(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="max", auto_adjust=True, progress=False,
                     multi_level_index=False)
    if df is None or df.empty:
        return pd.DataFrame()
    return df.dropna(subset=["Close"])


@st.cache_data(ttl=86400, show_spinner=False)
def company_name(ticker: str) -> str:
    try:
        info = yf.Ticker(ticker).info
        return info.get("shortName") or info.get("longName") or ticker
    except Exception:
        return ticker


@st.cache_data(ttl=900, show_spinner=False)
def load_watchlist(tickers: tuple[str, ...]) -> pd.DataFrame:
    raw = yf.download(list(tickers), period="1mo", auto_adjust=True, progress=False,
                      threads=True, multi_level_index=True)
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True,
                      progress=False, threads=False, multi_level_index=True)
    if raw is None or raw.empty:
        return pd.DataFrame()
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    keep = [t for t in tickers if t in prices.columns and prices[t].notna().any()]
    return prices[keep].dropna(how="any")


# --------------------------------------------------------------------------------------
# Indicators — from MA_RSI.ipynb
# --------------------------------------------------------------------------------------
def wilder_rsi(price: pd.Series, period: int = 14) -> pd.Series:
    """14-day RSI using Wilder's smoothing, exactly as in the notebook."""
    delta = price.diff()
    gain = delta.clip(lower=0).to_numpy()
    loss = (-delta.clip(upper=0)).to_numpy()
    n = len(price)
    avg_gain = np.full(n, np.nan)
    avg_loss = np.full(n, np.nan)
    if n > period:
        avg_gain[period] = gain[1:period + 1].mean()
        avg_loss[period] = loss[1:period + 1].mean()
        for i in range(period + 1, n):
            avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gain[i]) / period
            avg_loss[i] = (avg_loss[i - 1] * (period - 1) + loss[i]) / period
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
    rsi = pd.Series(rsi, index=price.index)
    ag = pd.Series(avg_gain, index=price.index)
    al = pd.Series(avg_loss, index=price.index)
    rsi = rsi.mask((al == 0) & (ag > 0), 100)
    rsi = rsi.mask((ag == 0) & (al > 0), 0)
    rsi = rsi.mask((ag == 0) & (al == 0), 50)
    return rsi


@st.cache_data(ttl=3600, show_spinner=False)
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    for w in (5, 20, 50, 100):
        out[f"MA{w}"] = close.rolling(w).mean()
    out["RSI"] = wilder_rsi(close)
    # Golden cross: MA50 crosses above MA100 (bullish). Death cross: crosses below.
    valid = out["MA50"].notna() & out["MA100"].notna()
    above = (out["MA50"] > out["MA100"]).where(valid)
    prev = above.shift(1)
    out["Golden"] = (above == True) & (prev == False)  # noqa: E712
    out["Death"] = (above == False) & (prev == True)  # noqa: E712
    return out


PERIODS = ["1M", "3M", "6M", "YTD", "1Y", "5Y", "MAX"]
PERIOD_LABELS = {"1M": "Past month", "3M": "Past 3 months", "6M": "Past 6 months",
                 "YTD": "Year to date", "1Y": "Past year", "5Y": "Past 5 years", "MAX": "All time"}


def period_start(last: pd.Timestamp, first: pd.Timestamp, period: str) -> pd.Timestamp:
    offsets = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3),
               "6M": pd.DateOffset(months=6), "1Y": pd.DateOffset(years=1),
               "5Y": pd.DateOffset(years=5)}
    if period == "MAX":
        return first
    if period == "YTD":
        return pd.Timestamp(year=last.year, month=1, day=1)
    return max(first, last - offsets[period])


# --------------------------------------------------------------------------------------
# Portfolio math — from the Portfolio Analytics notebook
# --------------------------------------------------------------------------------------
def portfolio_stats(w, mu, cov, rf):
    w = np.asarray(w, dtype=float)
    expected = float(w @ np.asarray(mu))
    vol = float(np.sqrt(w @ np.asarray(cov) @ w))
    sharpe = (expected - rf) / vol if vol > 0 else np.nan
    return expected, vol, sharpe


def optimize(mu, cov, rf, n):
    w0 = np.repeat(1 / n, n)
    bounds = [(0.0, 1.0)] * n
    budget = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    opts = {"ftol": 1e-11, "maxiter": 2000}
    min_vol = minimize(lambda w: portfolio_stats(w, mu, cov, rf)[1], w0, method="SLSQP",
                       bounds=bounds, constraints=[budget], options=opts)
    max_sh = minimize(lambda w: -portfolio_stats(w, mu, cov, rf)[2], w0, method="SLSQP",
                      bounds=bounds, constraints=[budget], options=opts)
    return min_vol, max_sh, bounds, budget


def realized_metrics(daily: pd.Series, rf: float) -> pd.Series:
    r = pd.Series(daily).dropna()
    daily_target = (1 + rf) ** (1 / TRADING_DAYS) - 1
    mean_ann = r.mean() * TRADING_DAYS
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (mean_ann - rf) / vol if vol > 0 else np.nan
    downside = np.sqrt(np.mean(np.minimum(r - daily_target, 0.0) ** 2)) * np.sqrt(TRADING_DAYS)
    sortino = (mean_ann - rf) / downside if downside > 0 else np.nan
    q05 = np.quantile(r, 0.05)
    var_95 = -q05
    es_95 = -r[r <= q05].mean()
    wealth = pd.concat([pd.Series([1.0]), (1 + r).cumprod().reset_index(drop=True)],
                       ignore_index=True)
    max_dd = (wealth / wealth.cummax() - 1).min()
    return pd.Series({"Annual mean": mean_ann, "Annual volatility": vol, "Sharpe": sharpe,
                      "Sortino": sortino, "VaR 95% (1-day)": var_95, "ES 95% (1-day)": es_95,
                      "Max drawdown": max_dd})


@st.cache_data(ttl=3600, show_spinner=False)
def run_portfolio(tickers: tuple[str, ...], start: str, end: str, rf: float, split: str) -> dict:
    prices = load_prices(tickers, start, end)
    if prices.empty or prices.shape[1] < 2:
        return {"error": "Need at least two assets with price data. Check the tickers and dates."}
    if len(prices) < TRADING_DAYS:
        return {"error": "Fewer than 252 common trading days. Widen the date range."}

    missing = [t for t in tickers if t not in prices.columns]
    names = list(prices.columns)
    n = len(names)
    returns = prices.pct_change().dropna()
    mu = returns.mean() * TRADING_DAYS
    cov = returns.cov() * TRADING_DAYS
    vol = returns.std() * np.sqrt(TRADING_DAYS)

    w_eq = np.repeat(1 / n, n)
    min_vol, max_sh, bounds, budget = optimize(mu, cov, rf, n)
    warnings = []
    if not min_vol.success:
        warnings.append(f"Min-volatility optimizer: {min_vol.message}")
    if not max_sh.success:
        warnings.append(f"Max-Sharpe optimizer: {max_sh.message}")
    weights = {"Equal weight": w_eq, "Minimum volatility": min_vol.x, "Maximum Sharpe": max_sh.x}

    daily = pd.DataFrame({k: returns @ w for k, w in weights.items()})
    metrics = pd.DataFrame({k: realized_metrics(daily[k], rf) for k in weights}).T

    # Random feasible portfolios
    rng = np.random.default_rng(42)
    rand_w = rng.dirichlet(np.ones(n), size=3000)
    rand_stats = np.array([portfolio_stats(w, mu, cov, rf) for w in rand_w])

    # Efficient frontier (upper branch)
    targets = np.linspace(portfolio_stats(min_vol.x, mu, cov, rf)[0], float(mu.max()), 50)
    frontier = []
    for t in targets:
        cons = [budget, {"type": "ineq", "fun": lambda w, t=t: float(w @ mu) - t}]
        res = minimize(lambda w: float(w @ cov @ w), min_vol.x, method="SLSQP", bounds=bounds,
                       constraints=cons, options={"ftol": 1e-11, "maxiter": 2000})
        if res.success and float(res.x @ mu) >= t - 1e-5:
            frontier.append(portfolio_stats(res.x, mu, cov, rf)[:2])
    frontier = np.array(frontier) if frontier else np.empty((0, 2))

    # Out-of-sample test
    oos = None
    train = returns.loc[returns.index < split]
    test = returns.loc[returns.index >= split]
    if len(train) > TRADING_DAYS and len(test) > 100:
        t_mu, t_cov = train.mean() * TRADING_DAYS, train.cov() * TRADING_DAYS
        t_min, t_sh, _, _ = optimize(t_mu, t_cov, rf, n)
        t_weights = {"Equal weight": w_eq, "Minimum volatility": t_min.x, "Maximum Sharpe": t_sh.x}
        t_daily = pd.DataFrame({k: test @ w for k, w in t_weights.items()})
        oos = {
            "train_range": (train.index.min().date(), train.index.max().date()),
            "test_range": (test.index.min().date(), test.index.max().date()),
            "weights": pd.DataFrame(t_weights, index=names),
            "metrics": pd.DataFrame({k: realized_metrics(t_daily[k], rf) for k in t_weights}).T,
            "daily": t_daily,
        }

    return {
        "error": None, "warnings": warnings, "missing": missing, "names": names,
        "prices": prices, "returns": returns, "mu": mu, "cov": cov, "vol": vol,
        "weights": weights, "daily": daily, "metrics": metrics,
        "rand_stats": rand_stats, "frontier": frontier, "oos": oos,
    }


# --------------------------------------------------------------------------------------
# Top bar & navigation (state kept in the URL so watchlist links work)
# --------------------------------------------------------------------------------------
DEFAULT_WATCHLIST = "AAPL,AMD,NVDA,MSFT,TSLA,SPY,QQQ"
qp = st.query_params
url_ticker = (qp.get("ticker") or "AMD").upper()
url_page = qp.get("page") or "Stocks"
url_watch = qp.get("wl") or DEFAULT_WATCHLIST

top_l, top_m, top_r = st.columns([1.2, 2.2, 1.4], vertical_alignment="center")
with top_l:
    st.markdown('<div class="brand"><span class="dot"></span>Tickerlab</div>', unsafe_allow_html=True)
with top_m:
    ticker = st.text_input("Search", value=url_ticker, placeholder="Search a ticker (e.g. AAPL)",
                           label_visibility="collapsed", key="ticker_search").strip().upper() or "AMD"
with top_r:
    page = st.segmented_control("Page", ["Stocks", "Portfolio"],
                                default=url_page if url_page in ("Stocks", "Portfolio") else "Stocks",
                                key="page", label_visibility="collapsed") or "Stocks"

st.query_params.update({"page": page, "ticker": ticker, "wl": url_watch})
st.markdown("<hr style='margin-top:.6rem !important'>", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Stocks page
# --------------------------------------------------------------------------------------
def render_watchlist(active: str) -> None:
    tickers = tuple(t.strip().upper() for t in url_watch.split(",") if t.strip())
    rows = ""
    if tickers:
        try:
            close = load_watchlist(tickers)
        except Exception:
            close = pd.DataFrame()
        for t in tickers:
            if t not in close.columns:
                continue
            s = close[t].dropna()
            if len(s) < 2:
                continue
            last, prev = float(s.iloc[-1]), float(s.iloc[-2])
            day = last / prev - 1
            month = last / float(s.iloc[0]) - 1
            href = f"?page=Stocks&ticker={quote(t)}&wl={quote(url_watch)}"
            rows += (
                f'<a class="wl-row{" active" if t == active else ""}" href="{href}" target="_self">'
                f'<div><div class="wl-sym">{html.escape(t)}</div>'
                f'<div class="wl-price">{money(last)}</div></div>'
                f'<div>{sparkline_svg(s.to_numpy(), tone(month))}</div>'
                f'<div class="wl-pill" style="background:{tone(day)}">{signed_pct(day)}</div>'
                f"</a>"
            )
    if not rows:
        rows = f'<div class="subtle" style="padding:.6rem 0">No watchlist data.</div>'
    st.markdown(f'<div class="card"><div class="card-title">Watchlist</div>{rows}</div>',
                unsafe_allow_html=True)
    st.caption("Day change · sparkline shows the past month")

    with st.expander("Edit watchlist"):
        new_wl = st.text_input("Tickers (comma separated)", value=url_watch, key="wl_edit")
        cleaned = ",".join(t.strip().upper() for t in new_wl.split(",") if t.strip())
        if cleaned and cleaned != url_watch:
            st.query_params["wl"] = cleaned
            st.rerun()


def stock_page(ticker: str) -> None:
    main, side = st.columns([3, 1.25], gap="large")

    with side:
        render_watchlist(ticker)

    with main:
        with st.spinner(f"Loading {ticker}…"):
            try:
                df = load_history(ticker)
            except Exception as exc:  # network or Yahoo issue
                st.error(f"Could not download data for **{ticker}**: {exc}")
                return
        if df.empty or len(df) < 30:
            st.error(f"No price data found for **{ticker}**. Check the symbol and try again.")
            return

        data = compute_indicators(df)
        period = st.session_state.get("period") or "1Y"
        overlays = st.session_state.get("overlays")
        if overlays is None:
            overlays = ["MA50", "MA100", "Crosses"]

        start = period_start(data.index[-1], data.index[0], period)
        win = data.loc[data.index >= start]
        first, last = float(win["Close"].iloc[0]), float(win["Close"].iloc[-1])
        chg, pct = last - first, last / first - 1
        color = tone(chg)

        st.markdown(
            f'<div class="eyebrow">{html.escape(ticker)}</div>'
            f'<div class="name">{html.escape(company_name(ticker))}</div>'
            f'<div class="price">{money(last)}</div>'
            f'<div class="change" style="color:{color}">{signed_money(chg)} ({signed_pct(pct)})'
            f'<span class="muted">{PERIOD_LABELS[period]}</span></div>',
            unsafe_allow_html=True,
        )

        # ---- Main price chart
        fig = go.Figure()
        for ma, c in MA_COLORS.items():
            if ma in overlays:
                fig.add_trace(go.Scatter(x=win.index, y=win[ma], name=ma, mode="lines",
                                         line=dict(color=c, width=1.2),
                                         hovertemplate=f"{ma} $%{{y:,.2f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=win.index, y=win["Close"], name="Price", mode="lines",
                                 line=dict(color=color, width=2.2),
                                 hovertemplate="$%{y:,.2f}<extra></extra>"))
        if "Crosses" in overlays:
            g = win[win["Golden"]]
            d = win[win["Death"]]
            fig.add_trace(go.Scatter(x=g.index, y=g["Close"], mode="markers", name="Golden cross",
                                     marker=dict(symbol="triangle-up", size=11, color=GREEN,
                                                 line=dict(color=BG, width=1)),
                                     hovertemplate="Golden cross<extra></extra>"))
            fig.add_trace(go.Scatter(x=d.index, y=d["Close"], mode="markers", name="Death cross",
                                     marker=dict(symbol="triangle-down", size=11, color=RED,
                                                 line=dict(color=BG, width=1)),
                                     hovertemplate="Death cross<extra></extra>"))
        fig.add_hline(y=first, line=dict(color=MUTED, width=1, dash="dot"))
        style_fig(fig, height=400, legend=len(overlays) > 0)
        fig.update_xaxes(hoverformat="%b %d, %Y")
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

        st.segmented_control("Range", PERIODS, default="1Y", key="period",
                             label_visibility="collapsed")
        st.pills("Indicators", ["MA5", "MA20", "MA50", "MA100", "Crosses"],
                 selection_mode="multi", default=["MA50", "MA100", "Crosses"],
                 key="overlays", label_visibility="collapsed")

        st.markdown("<hr>", unsafe_allow_html=True)

        # ---- RSI
        rsi_now = float(data["RSI"].iloc[-1])
        if rsi_now >= 70:
            badge, bcol = "Overbought", RED
        elif rsi_now <= 30:
            badge, bcol = "Oversold", GREEN
        else:
            badge, bcol = "Neutral", MUTED
        st.markdown(
            f'<div class="section">Relative Strength Index (14) '
            f'<span class="badge" style="background:{bcol}22;color:{bcol};margin-left:.4rem">'
            f"{rsi_now:.1f} · {badge}</span></div>",
            unsafe_allow_html=True,
        )
        rfig = go.Figure()
        rfig.add_hrect(y0=70, y1=100, fillcolor=RED, opacity=0.07, line_width=0)
        rfig.add_hrect(y0=0, y1=30, fillcolor=GREEN, opacity=0.07, line_width=0)
        rfig.add_hline(y=70, line=dict(color=RED, width=1, dash="dash"))
        rfig.add_hline(y=30, line=dict(color=GREEN, width=1, dash="dash"))
        rfig.add_hline(y=50, line=dict(color=MUTED, width=1, dash="dot"))
        rfig.add_trace(go.Scatter(x=win.index, y=win["RSI"], mode="lines", name="RSI",
                                  line=dict(color="#B388FF", width=1.6),
                                  hovertemplate="RSI %{y:.1f}<extra></extra>"))
        style_fig(rfig, height=190)
        rfig.update_yaxes(range=[0, 100], showticklabels=True, tickvals=[30, 50, 70])
        rfig.update_xaxes(hoverformat="%b %d, %Y")
        st.plotly_chart(rfig, width="stretch", config=PLOT_CONFIG)
        st.markdown('<div class="subtle">Above 70 is commonly read as overbought, below 30 as '
                    "oversold. Wilder's smoothing method.</div>", unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)

        # ---- Key statistics
        st.markdown('<div class="section">Key statistics</div>', unsafe_allow_html=True)
        lastrow = data.iloc[-1]
        yr = data.iloc[-TRADING_DAYS:]
        ma50, ma100 = lastrow["MA50"], lastrow["MA100"]
        trend = "—"
        if pd.notna(ma50) and pd.notna(ma100):
            trend = (f'<span style="color:{GREEN}">Bullish</span>' if ma50 > ma100
                     else f'<span style="color:{RED}">Bearish</span>')
        stat_grid([
            ("Open", money(lastrow["Open"])),
            ("High", money(lastrow["High"])),
            ("Low", money(lastrow["Low"])),
            ("Volume", human_volume(lastrow["Volume"])),
            ("52 Wk high", money(yr["High"].max())),
            ("52 Wk low", money(yr["Low"].min())),
            ("Avg volume (30D)", human_volume(data["Volume"].iloc[-30:].mean())),
            ("RSI (14)", f"{rsi_now:.1f}"),
            ("MA50", money(ma50) if pd.notna(ma50) else "—"),
            ("MA100", money(ma100) if pd.notna(ma100) else "—"),
            ("MA50 vs MA100", trend),
            ("Last close", data.index[-1].strftime("%b %d, %Y")),
        ])

        st.markdown("<hr>", unsafe_allow_html=True)

        # ---- Signals
        st.markdown('<div class="section">Recent crossover signals</div>', unsafe_allow_html=True)
        sig = data.loc[data["Golden"] | data["Death"]].tail(6).iloc[::-1]
        if sig.empty:
            st.markdown('<div class="subtle">No MA50 / MA100 crossovers in the available history.</div>',
                        unsafe_allow_html=True)
        else:
            rows = ""
            for ts, row in sig.iterrows():
                kind, c = ("Golden cross · bullish", GREEN) if row["Golden"] else ("Death cross · bearish", RED)
                rows += (f'<div class="signal-row"><span style="color:{c};font-weight:600">{kind}</span>'
                         f'<span class="subtle">{ts.strftime("%b %d, %Y")} · {money(row["Close"])}</span></div>')
            st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)
            st.markdown('<div class="subtle" style="margin-top:.5rem">A golden cross is when the 50-day '
                        "moving average crosses above the 100-day; a death cross is the reverse.</div>",
                        unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Portfolio page
# --------------------------------------------------------------------------------------
def pct_table(df: pd.DataFrame) -> "pd.io.formats.style.Styler":
    fmt = {}
    for c in df.columns:
        fmt[c] = "{:.2f}" if c in ("Sharpe", "Sortino") else "{:.2%}"
    return df.style.format(fmt)


def portfolio_page() -> None:
    main, side = st.columns([3, 1.25], gap="large")

    with side:
        st.markdown('<div class="card-title" style="border:none">Settings</div>', unsafe_allow_html=True)
        assets_str = st.text_input("Assets", "SPY, QQQ, IWM, TLT, GLD",
                                   help="Comma-separated Yahoo Finance symbols")
        c1, c2 = st.columns(2)
        start = c1.date_input("Start", date(2020, 1, 1), key="pf_start")
        end = c2.date_input("End", date(2026, 1, 1), key="pf_end", help="End date is exclusive")
        rf = st.number_input("Risk-free rate (%)", 0.0, 20.0, 4.0, 0.25) / 100
        value = st.number_input("Portfolio value ($)", 1_000, 100_000_000, 100_000, 1_000)
        split = st.date_input("Out-of-sample split", date(2024, 1, 1), key="pf_split")

    tickers = tuple(dict.fromkeys(t.strip().upper() for t in assets_str.split(",") if t.strip()))
    with main:
        if len(tickers) < 2:
            st.warning("Enter at least two tickers.")
            return
        if start >= end:
            st.warning("Start date must be before the end date.")
            return
        with st.spinner("Downloading prices and optimizing portfolios…"):
            try:
                res = run_portfolio(tickers, str(start), str(end), float(rf), str(split))
            except Exception as exc:
                st.error(f"Could not build the portfolio: {exc}")
                return
        if res["error"]:
            st.error(res["error"])
            return
        if res["missing"]:
            st.warning(f"No data for: {', '.join(res['missing'])}. They were left out.")
        for w in res["warnings"]:
            st.warning(w)

        names = res["names"]
        strategy = st.session_state.get("strategy") or "Maximum Sharpe"
        daily = res["daily"][strategy]
        wealth = value * (1 + daily).cumprod()
        end_val = float(wealth.iloc[-1])
        chg, pct = end_val - value, end_val / value - 1
        color = tone(chg)

        st.markdown(
            f'<div class="eyebrow">PORTFOLIO · {html.escape(strategy.upper())}</div>'
            f'<div class="price">{money(end_val)}</div>'
            f'<div class="change" style="color:{color}">{signed_money(chg)} ({signed_pct(pct)})'
            f'<span class="muted">Since {daily.index[0].strftime("%b %d, %Y")} · daily rebalanced, '
            f"in-sample weights</span></div>",
            unsafe_allow_html=True,
        )
        fig = go.Figure(go.Scatter(x=wealth.index, y=wealth, mode="lines",
                                   line=dict(color=color, width=2.2),
                                   hovertemplate="$%{y:,.2f}<extra></extra>"))
        fig.add_hline(y=value, line=dict(color=MUTED, width=1, dash="dot"))
        style_fig(fig, height=360)
        fig.update_xaxes(hoverformat="%b %d, %Y")
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

        st.segmented_control("Strategy", list(STRATEGY_COLORS), default="Maximum Sharpe",
                             key="strategy", label_visibility="collapsed")
        st.markdown("<hr>", unsafe_allow_html=True)

        m = res["metrics"].loc[strategy]
        stat_grid([
            ("Sharpe", f"{m['Sharpe']:.2f}"),
            ("Sortino", f"{m['Sortino']:.2f}"),
            ("Annual volatility", f"{m['Annual volatility']:.2%}"),
            ("1-day VaR 95%", money(m["VaR 95% (1-day)"] * value, 0)),
            ("1-day ES 95%", money(m["ES 95% (1-day)"] * value, 0)),
            ("Max drawdown", f'<span style="color:{RED}">{m["Max drawdown"]:.2%}</span>'),
        ], cols=6)
        st.markdown("<hr>", unsafe_allow_html=True)

        tabs = st.tabs(["Assets", "Risk", "Efficient frontier", "Correlation",
                        "Diversification", "Out-of-sample"])

        # ---- Assets
        with tabs[0]:
            prices = res["prices"]
            idx = prices / prices.iloc[0] * 100
            afig = go.Figure()
            for t in idx.columns:
                afig.add_trace(go.Scatter(x=idx.index, y=idx[t], name=t, mode="lines",
                                          line=dict(width=1.6),
                                          hovertemplate=f"{t} %{{y:,.1f}}<extra></extra>"))
            afig.add_hline(y=100, line=dict(color=MUTED, width=1, dash="dot"))
            style_fig(afig, height=340, axes=True, legend=True)
            afig.update_xaxes(hoverformat="%b %d, %Y")
            st.markdown('<div class="subtle">Growth of 100 invested in each asset (adjusted prices)</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(afig, width="stretch", config=PLOT_CONFIG)
            summary = pd.DataFrame({"Annual mean return": res["mu"], "Annual volatility": res["vol"]})
            st.dataframe(summary.style.format("{:.2%}"), width="stretch")
            st.caption(f"{len(res['returns']):,} daily observations · arithmetic annualization "
                       "(daily mean × 252), not CAGR")

        # ---- Risk
        with tabs[1]:
            table = res["metrics"].copy()
            table["VaR 95% ($)"] = table["VaR 95% (1-day)"] * value
            table["ES 95% ($)"] = table["ES 95% (1-day)"] * value
            fmt = {c: "{:.2%}" for c in table.columns}
            fmt.update({"Sharpe": "{:.2f}", "Sortino": "{:.2f}",
                        "VaR 95% ($)": "${:,.0f}", "ES 95% ($)": "${:,.0f}"})
            st.dataframe(table.style.format(fmt), width="stretch")

            all_w = (1 + res["daily"]).cumprod()
            dd = all_w / all_w.cummax() - 1
            dfig = go.Figure()
            for k in dd.columns:
                dfig.add_trace(go.Scatter(x=dd.index, y=dd[k], name=k, mode="lines",
                                          line=dict(color=STRATEGY_COLORS[k], width=1.4),
                                          hovertemplate=f"{k} %{{y:.1%}}<extra></extra>"))
            style_fig(dfig, height=280, axes=True, legend=True)
            dfig.update_yaxes(tickformat=".0%")
            dfig.update_xaxes(hoverformat="%b %d, %Y")
            st.markdown('<div class="section" style="margin-top:1rem">Drawdowns from prior peaks</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(dfig, width="stretch", config=PLOT_CONFIG)

            cutoff = float(np.quantile(daily, 0.05))
            hfig = go.Figure(go.Histogram(x=daily, nbinsx=60,
                                          marker=dict(color=STRATEGY_COLORS[strategy],
                                                      line=dict(color=BG, width=0.5)),
                                          hovertemplate="%{x:.2%}: %{y} days<extra></extra>"))
            hfig.add_vline(x=cutoff, line=dict(color=RED, width=2, dash="dash"),
                           annotation_text=f"5th pct {cutoff:.2%}", annotation_font_color=RED)
            style_fig(hfig, height=260, axes=True, hover="closest")
            hfig.update_xaxes(tickformat=".1%", showspikes=False)
            st.markdown(f'<div class="section" style="margin-top:1rem">Daily returns & 95% VaR · '
                        f"{html.escape(strategy)}</div>", unsafe_allow_html=True)
            st.plotly_chart(hfig, width="stretch", config=PLOT_CONFIG)
            st.caption(f"Historical 1-day VaR (95%) on {money(value, 0)}: {money(-cutoff * value, 0)}. "
                       "VaR is an empirical quantile, not a maximum loss.")

        # ---- Efficient frontier
        with tabs[2]:
            rs, fr = res["rand_stats"], res["frontier"]
            ffig = go.Figure()
            ffig.add_trace(go.Scatter(
                x=rs[:, 1] * 100, y=rs[:, 0] * 100, mode="markers", name="Random portfolios",
                marker=dict(size=4, color=rs[:, 2], opacity=0.55,
                            colorscale=[[0, "#1B2A1F"], [0.5, "#2E7D32"], [1, GREEN]],
                            colorbar=dict(title=dict(text="Sharpe", font=dict(color=MUTED)),
                                          tickfont=dict(color=MUTED), thickness=10, outlinewidth=0)),
                hovertemplate="Vol %{x:.1f}% · Return %{y:.1f}%<extra></extra>"))
            if len(fr):
                ffig.add_trace(go.Scatter(x=fr[:, 1] * 100, y=fr[:, 0] * 100, mode="lines",
                                          name="Efficient frontier", line=dict(color=TEXT, width=2.5),
                                          hovertemplate="Vol %{x:.1f}% · Return %{y:.1f}%<extra></extra>"))
            for k, w in res["weights"].items():
                r_, v_, s_ = portfolio_stats(w, res["mu"], res["cov"], rf)
                ffig.add_trace(go.Scatter(x=[v_ * 100], y=[r_ * 100], mode="markers", name=k,
                                          marker=dict(size=14, color=STRATEGY_COLORS[k],
                                                      line=dict(color=BG, width=2)),
                                          hovertemplate=f"{k}<br>Vol %{{x:.1f}}% · Return %{{y:.1f}}%"
                                                        f" · Sharpe {s_:.2f}<extra></extra>"))
            style_fig(ffig, height=440, axes=True, legend=True, hover="closest")
            ffig.update_xaxes(title=dict(text="Annual volatility (%)", font=dict(color=MUTED)),
                              showspikes=False)
            ffig.update_yaxes(title=dict(text="Annual mean return (%)", font=dict(color=MUTED)))
            st.plotly_chart(ffig, width="stretch", config=PLOT_CONFIG)
            alloc = pd.DataFrame(res["weights"], index=names)
            st.dataframe(alloc.style.format("{:.1%}"), width="stretch")
            st.caption("Long-only, fully invested, no position caps. Optimized on the same sample "
                       "used to evaluate it, so this is an in-sample illustration.")

        # ---- Correlation
        with tabs[3]:
            corr = res["returns"].corr()
            cfig = go.Figure(go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                colorscale=[[0, RED], [0.5, "#15181B"], [1, GREEN]],
                text=np.round(corr.values, 2), texttemplate="%{text}",
                textfont=dict(color=TEXT, size=12),
                hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
                colorbar=dict(tickfont=dict(color=MUTED), thickness=10, outlinewidth=0)))
            style_fig(cfig, height=420, axes=True, hover="closest")
            cfig.update_xaxes(showgrid=False, showspikes=False)
            cfig.update_yaxes(showgrid=False, autorange="reversed")
            st.plotly_chart(cfig, width="stretch", config=PLOT_CONFIG)
            st.caption("Historical daily-return correlations. Correlations can change, "
                       "especially during market stress.")

        # ---- Diversification
        with tabs[4]:
            st.markdown('<div class="subtle">Two hypothetical assets: how portfolio volatility depends '
                        "on correlation.</div>", unsafe_allow_html=True)
            d1, d2, d3 = st.columns(3)
            s1 = d1.slider("Asset 1 volatility", 0.05, 0.60, 0.20, 0.01, format="%.2f")
            s2 = d2.slider("Asset 2 volatility", 0.05, 0.60, 0.20, 0.01, format="%.2f")
            w1 = d3.slider("Weight in asset 1", 0.0, 1.0, 0.5, 0.05, format="%.2f")
            w2 = 1 - w1
            rho = np.linspace(-1, 1, 101)
            sig = np.sqrt(np.maximum(w1**2 * s1**2 + w2**2 * s2**2 + 2 * w1 * w2 * s1 * s2 * rho, 0))
            vfig = go.Figure(go.Scatter(x=rho, y=sig * 100, mode="lines",
                                        line=dict(color=GREEN, width=2.4),
                                        hovertemplate="ρ %{x:.2f} → σ %{y:.2f}%<extra></extra>"))
            style_fig(vfig, height=320, axes=True)
            vfig.update_xaxes(title=dict(text="Correlation", font=dict(color=MUTED)))
            vfig.update_yaxes(title=dict(text="Portfolio volatility (%)", font=dict(color=MUTED)))
            st.plotly_chart(vfig, width="stretch", config=PLOT_CONFIG)

        # ---- Out-of-sample
        with tabs[5]:
            oos = res["oos"]
            if oos is None:
                st.info("Not enough data on both sides of the split date. Need more than 252 "
                        "training days and 100 test days.")
            else:
                (a, b), (c, d) = oos["train_range"], oos["test_range"]
                st.markdown(f'<div class="subtle">Weights estimated on {a} → {b}. '
                            f"Evaluated on {c} → {d}.</div>", unsafe_allow_html=True)
                ow = (1 + oos["daily"]).cumprod() * value
                ofig = go.Figure()
                for k in ow.columns:
                    ofig.add_trace(go.Scatter(x=ow.index, y=ow[k], name=k, mode="lines",
                                              line=dict(color=STRATEGY_COLORS[k], width=1.8),
                                              hovertemplate=f"{k} $%{{y:,.0f}}<extra></extra>"))
                ofig.add_hline(y=value, line=dict(color=MUTED, width=1, dash="dot"))
                style_fig(ofig, height=320, axes=True, legend=True)
                ofig.update_xaxes(hoverformat="%b %d, %Y")
                st.plotly_chart(ofig, width="stretch", config=PLOT_CONFIG)
                st.dataframe(pct_table(oos["metrics"]), width="stretch")
                st.dataframe(oos["weights"].style.format("{:.1%}"), width="stretch")
                st.caption("Does the in-sample ranking survive out of sample? A simple holdout test; "
                           "no transaction costs, taxes or re-estimation.")

    # Allocation card for the selected strategy
    with side:
        w = res["weights"][strategy]
        order = np.argsort(-w)
        rows = ""
        for i in order:
            pct_w = float(w[i])
            rows += (f'<div class="alloc-row"><div class="alloc-top"><span style="font-weight:600">'
                     f"{html.escape(names[i])}</span><span>{pct_w:.1%}</span></div>"
                     f'<div class="alloc-bar"><div class="alloc-fill" style="width:{pct_w * 100:.1f}%;'
                     f'background:{STRATEGY_COLORS[strategy]}"></div></div></div>')
        st.markdown(f'<div class="card" style="margin-top:1rem"><div class="card-title">'
                    f"Allocation · {html.escape(strategy)}</div>{rows}</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------------------
if page == "Portfolio":
    portfolio_page()
else:
    stock_page(ticker)

st.markdown(
    '<div class="disclaimer">Tickerlab is an educational project. Market data from Yahoo Finance via '
    "yfinance and may be delayed or inaccurate. Nothing here is investment advice. Past performance "
    "does not guarantee future results.</div>",
    unsafe_allow_html=True,
)
