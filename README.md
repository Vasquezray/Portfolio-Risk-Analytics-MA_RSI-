# Streamlit App Construction Demo — Technical Analysis & Portfolio Risk

An interactive Streamlit app that turns two Jupyter/Colab notebooks into a single web dashboard:

1. **`MA_RSI.ipynb`** — technical analysis of a single stock: moving averages, golden-cross signals and the 14-day RSI.
2. **`Portfolio_Analytics_Risk_Google_Colab_Lecture.ipynb`** — multi-asset portfolio construction, diversification, the efficient frontier and portfolio risk metrics.

All market data is pulled live from Yahoo Finance via `yfinance`. No data is stored in the repo.

> **Educational use only.** Nothing in this app is investment advice. Results depend on Yahoo Finance data quality, the date range chosen, the risk-free-rate assumption and data-cleaning choices. Trading costs, taxes and market impact are ignored.

---

## Features

### Page 1 — Stock Technicals (from `MA_RSI.ipynb`)

| Feature | Details |
|---|---|
| Ticker input | Any Yahoo Finance symbol (default `AMD` / `AAPL`) |
| Lookback | Period selector (e.g. 1y, 2y, 5y) or custom start date |
| Price chart | Closing price over time |
| Moving averages | MA5, MA20, MA50, MA100 overlaid on price |
| Golden / death cross | Flags where MA50 crosses above (bullish) or below (bearish) MA100 |
| RSI (14) | Wilder's smoothing method, with overbought (70), oversold (30) and midline (50) bands |
| Edge cases | RSI set to 100 when average loss = 0, 0 when average gain = 0, and 50 when both are 0 |

### Page 2 — Portfolio Analytics & Risk (from the portfolio lecture notebook)

| Section | What it shows |
|---|---|
| Asset universe | Default ETFs: `SPY`, `QQQ`, `IWM`, `TLT`, `GLD` (editable) and start/end dates (default 2020-01-01 to 2026-01-01) |
| Growth of 100 | Indexed adjusted prices for each asset |
| Return summary | Annualized arithmetic mean return and volatility (252 trading days) |
| Equal-weight portfolio | Daily-rebalanced constant-mix portfolio and its growth of $1 |
| Correlation heatmap | Pairwise daily-return correlations |
| Diversification demo | Two-asset portfolio volatility as correlation moves from −1 to +1 |
| Random portfolios | 3,000 Dirichlet-sampled long-only portfolios colored by Sharpe ratio |
| Optimization | Minimum-volatility and maximum-Sharpe portfolios (SciPy SLSQP, long-only, fully invested) |
| Efficient frontier | Optimized upper branch from the min-vol portfolio to the highest-return asset |
| Risk metrics | Annual mean, volatility, Sharpe, Sortino, 1-day 95% VaR and Expected Shortfall (fraction and $), max drawdown |
| Growth & drawdowns | Cumulative wealth and peak-to-trough drawdowns for all three strategies |
| VaR histogram | Daily return distribution with the 5th-percentile cutoff |
| Out-of-sample test | Weights fit before a split date (default 2024-01-01) and evaluated on later data |

**Sidebar settings:** risk-free rate (default 4%), portfolio value for dollar VaR (default $100,000), split date for the out-of-sample test.

---

## Project structure

```
Streamlit App Construction Demo/
├── app.py            # Streamlit entry point (pages, sidebar, charts)
├── edgar.py          # Helper module for SEC EDGAR filings data
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── .gitignore        # Rename "_.gitignore" to ".gitignore" before committing
```

The original notebooks (`MA_RSI.ipynb` and `Portfolio_Analytics_Risk_Google_Colab_Lecture.ipynb`) can be kept in a `notebooks/` folder for reference.

---

## Getting started

### 1. Requirements
- Python 3.10 or newer
- Internet access (Yahoo Finance and SEC EDGAR are queried live)

### 2. Set up a virtual environment

```bash
cd "Streamlit App Construction Demo"
python -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

Streamlit opens the app at <http://localhost:8501>.

---

## Converting notebook code to Streamlit

A few changes are needed when moving the notebook code into `app.py`:

| Notebook | Streamlit |
|---|---|
| `plt.show()` | `st.pyplot(fig)` (pass the figure object) |
| `display(df)` | `st.dataframe(df)` |
| `print(...)` | `st.write(...)` or `st.metric(...)` |
| `%pip install ...` | Remove; dependencies come from `requirements.txt` |
| Hard-coded `ticker = "AMD"` | `st.text_input("Ticker", "AMD")` |
| Hard-coded tickers/dates | `st.multiselect`, `st.date_input`, `st.slider` in the sidebar |
| Repeated downloads | Wrap `yf.download` in a function decorated with `@st.cache_data(ttl=3600)` |

Other tips:
- `yf.download` returns multi-index columns for several tickers. Use `data["Close"].squeeze()` for a single ticker and `raw["Close"]` for several, as the notebooks do.
- Check `if data.empty:` and show `st.error(...)` instead of raising, so a bad ticker does not crash the app.
- Call `plt.close(fig)` after `st.pyplot(fig)` to avoid memory build-up on reruns.

---

## Deploying to Streamlit Community Cloud

1. Push this folder to a GitHub repository (make sure the file is named `.gitignore`, not `_.gitignore`).
2. Go to <https://share.streamlit.io>, click **New app**, and pick the repo, branch and `app.py`.
3. Streamlit Cloud installs everything in `requirements.txt` automatically.
4. If `edgar.py` needs a contact email for the SEC `User-Agent` header, store it in **Settings → Secrets** and read it with `st.secrets`, not in code.

---

## Key formulas

- **Simple return:** $R_t = P_t / P_{t-1} - 1$
- **Annualized mean / volatility:** daily mean × 252, daily std × √252
- **Portfolio variance:** $\sigma_p^2 = \mathbf w^\top \Sigma \mathbf w$
- **Sharpe:** $(\mu_p - r_f) / \sigma_p$
- **Sortino:** $(\mu_p - T) / \sigma_d$, downside deviation around a daily target equal to the risk-free rate
- **VaR 95%:** $-Q_{0.05}(R_p)$ · **ES 95%:** negative mean of returns at or below that quantile
- **Max drawdown:** largest fall of the wealth index from its running peak
- **RSI:** $100 - 100 / (1 + RS)$, with $RS$ = Wilder-smoothed average gain / average loss over 14 days

---

## References

- Markowitz, H. (1952). *Portfolio Selection*. The Journal of Finance, 7(1), 77–91.
- Sharpe, W. F. (1966). *Mutual Fund Performance*. The Journal of Business, 39(1), 119–138.
- [Streamlit docs](https://docs.streamlit.io) · [yfinance](https://github.com/ranaroussi/yfinance) · [SciPy optimize](https://docs.scipy.org/doc/scipy/reference/optimize.html)
