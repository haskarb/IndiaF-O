# India F&O Swing & Positional Advisor

A Streamlit + Python analytics dashboard that scans liquid NSE Futures & Options stocks and indices, evaluates multi-factor technical and derivatives signals, and recommends directional stock/futures trade plans alongside risk-defined option strategies.

> **Educational Disclaimer:** This application is built for educational and quantitative research purposes only and does not constitute SEBI-registered investment or trading advice. Always verify live quotes, lot sizes, margins, and risk parameters with your broker before placing trades.

---

## Features

- **Multi-Factor Conviction Scoring (0–100):**
  - **Trend & Structure (0–28):** EMA 20/50/200 alignment, ADX(14) trend strength, and 20-day Donchian breakout proximity.
  - **Momentum & Relative Strength (0–18):** Wilder RSI(14), MACD histogram direction, 20-day relative strength vs NIFTY 50, and 5d/20d volume expansion.
  - **Derivatives Confirmation (0–28):** OI buildup classification (`Long Buildup`, `Short Covering`, `Short Buildup`, `Long Unwinding`), Put-Call Ratio (PCR), and distance to Call/Put OI resistance/support walls.
  - **Volatility & Risk-Reward (0–16):** ATR% volatility sanity, IV vs Historical Volatility (HV20) regime, and setup Risk:Reward ratio.
  - **News & Catalysts (0–10):** Financial-lexicon sentiment across recent headlines (`yfinance` + Google News India RSS), recency decay, Indian F&O catalyst tagging, and upcoming quarterly results IV-crush / gap-risk alerts.
- **Concrete Swing Stock & Futures Plans:** Entry zone, ATR + OI-wall-anchored stop-loss, Target 1 & Target 2, Risk:Reward, estimated SPAN+Exposure margin, and risk-budgeted lot sizing.
- **Automated Option Strategy Engine:** Recommends IV-regime-aware positional strategies (Bull Call Spread, Bull Put Spread, Long Call, Bear Put Spread, Bear Call Spread, Iron Condor) with exact breakevens, analytical lognormal Probability of Profit (PoP), net Greeks, and interactive Strategy Lab strike/lot customization.
- **Free Data + Zerodha Kite Connect Ready:**
  - Works out-of-the-box with Yahoo Finance (`yfinance`) + NSE public option chain + Google News India RSS, plus an offline deterministic **Demo Snapshot** mode.
  - **Zerodha Kite Connect Integration:** Connect your Kite API key/secret via `.env` + in-app daily login to fetch live NFO option chains, real futures OI changes, India VIX, sync available margin/positions/holdings, and stage `BUY`-first F&O orders with dry-run simulation and dual-confirmation safety gates.
  - Also includes a `BrokerProvider` template (`src/fno_advisor/data/broker_adapter.py`) for Upstox, Dhan, or Angel One.
- **Paper Trade Log:** Save stock or option strategy ideas locally to `data/paper_trades.json` and track status (`Watching`, `Paper Open`, `Closed`).

---

## Quickstart

```bash
uv sync --python 3.12
uv run streamlit run app.py
```

### Zerodha Kite Connect Setup (Optional)

1. Create an app in the [Kite Connect Developer Portal](https://developers.kite.trade/) with redirect URL `http://127.0.0.1:8501/`.
2. Copy `.env.example` to `.env` and fill in `KITE_API_KEY` and `KITE_API_SECRET`.
3. Launch the dashboard, open **Zerodha Kite Connection** in the sidebar, click the Kite Login link, and paste the `request_token` (or full redirect URL) to authenticate for the day.
4. Switch **Data Feed** to **Zerodha Kite (Live)**, or stage trades from any tab into the **Kite Portfolio & Orders** tab (which enforces **Dry Run** by default and places `BUY` hedge legs before `SELL` legs).

To run the test suite:

```bash
uv run pytest -v
```

---

## Architecture

- `src/fno_advisor/models.py`: Typed dataclasses for options, chains, technicals, derivatives, trade plans, and recommendations.
- `src/fno_advisor/scanner.py`: Deep scanning module (`scan_universe`) unifying market data fetching, scoring, and regime synthesis behind a single interface.
- `src/fno_advisor/analytics/`: Pure calculation modules (`black_scholes.py`, `technicals.py`, `derivatives.py`, `strategies.py`, `recommender.py`).
- `src/fno_advisor/data/`: Universe metadata (`universe.py`), `MarketDataProvider` protocol (`base.py`), `LiveFreeProvider` (`live_provider.py`, `nse_client.py`), `DemoProvider` (`demo_provider.py`), and `BrokerProvider` template (`broker_adapter.py`).
- `src/fno_advisor/storage/trade_log.py`: Local JSON paper-trade persistence.
- `src/fno_advisor/ui/`: Plotly chart builders (`charts.py`) and formatted Streamlit components (`components.py`).
- `app.py`: Multi-tab Streamlit dashboard (`Top Picks`, `Stock Deep Dive`, `Option Strategy Lab`, `Full F&O Screener`, `Paper Trade Log`).
