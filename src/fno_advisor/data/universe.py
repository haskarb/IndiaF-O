"""Curated NSE F&O universe metadata, presets, and custom symbol resolution."""

from __future__ import annotations

from fno_advisor.models import StockMeta

FNO_UNIVERSE: dict[str, StockMeta] = {
    # Indices
    "NIFTY": StockMeta("NIFTY", "^NSEI", "NIFTY 50 Index", "Index", 75, 50.0, is_index=True),
    "BANKNIFTY": StockMeta("BANKNIFTY", "^NSEBANK", "NIFTY Bank Index", "Index", 30, 100.0, is_index=True),
    "FINNIFTY": StockMeta("FINNIFTY", "NIFTY_FIN_SERVICE.NS", "NIFTY Financial Services", "Index", 65, 50.0, is_index=True),
    # Banking & Financials
    "HDFCBANK": StockMeta("HDFCBANK", "HDFCBANK.NS", "HDFC Bank Ltd", "Banking & Finance", 550, 20.0),
    "ICICIBANK": StockMeta("ICICIBANK", "ICICIBANK.NS", "ICICI Bank Ltd", "Banking & Finance", 700, 20.0),
    "SBIN": StockMeta("SBIN", "SBIN.NS", "State Bank of India", "Banking & Finance", 750, 10.0),
    "AXISBANK": StockMeta("AXISBANK", "AXISBANK.NS", "Axis Bank Ltd", "Banking & Finance", 625, 20.0),
    "KOTAKBANK": StockMeta("KOTAKBANK", "KOTAKBANK.NS", "Kotak Mahindra Bank", "Banking & Finance", 400, 20.0),
    "BAJFINANCE": StockMeta("BAJFINANCE", "BAJFINANCE.NS", "Bajaj Finance Ltd", "Banking & Finance", 125, 100.0),
    "JIOFIN": StockMeta("JIOFIN", "JIOFIN.NS", "Jio Financial Services", "Banking & Finance", 1650, 5.0),
    # IT Services
    "TCS": StockMeta("TCS", "TCS.NS", "Tata Consultancy Services", "IT", 175, 50.0),
    "INFY": StockMeta("INFY", "INFY.NS", "Infosys Ltd", "IT", 400, 20.0),
    "HCLTECH": StockMeta("HCLTECH", "HCLTECH.NS", "HCL Technologies", "IT", 350, 20.0),
    "TECHM": StockMeta("TECHM", "TECHM.NS", "Tech Mahindra Ltd", "IT", 600, 20.0),
    # Energy, Power & Infra
    "RELIANCE": StockMeta("RELIANCE", "RELIANCE.NS", "Reliance Industries", "Energy & Infra", 500, 20.0),
    "ONGC": StockMeta("ONGC", "ONGC.NS", "Oil & Natural Gas Corp", "Energy & Infra", 2250, 5.0),
    "NTPC": StockMeta("NTPC", "NTPC.NS", "NTPC Ltd", "Energy & Infra", 1500, 5.0),
    "POWERGRID": StockMeta("POWERGRID", "POWERGRID.NS", "Power Grid Corp", "Energy & Infra", 1800, 5.0),
    "LT": StockMeta("LT", "LT.NS", "Larsen & Toubro", "Energy & Infra", 150, 50.0),
    "ADANIENT": StockMeta("ADANIENT", "ADANIENT.NS", "Adani Enterprises", "Energy & Infra", 300, 50.0),
    # Auto
    "TATAMOTORS": StockMeta("TATAMOTORS", "TATAMOTORS.NS", "Tata Motors Ltd", "Auto", 550, 10.0),
    "M&M": StockMeta("M&M", "M&M.NS", "Mahindra & Mahindra", "Auto", 350, 50.0),
    "MARUTI": StockMeta("MARUTI", "MARUTI.NS", "Maruti Suzuki India", "Auto", 50, 100.0),
    "BAJAJ-AUTO": StockMeta("BAJAJ-AUTO", "BAJAJ-AUTO.NS", "Bajaj Auto Ltd", "Auto", 75, 100.0),
    # Pharma
    "SUNPHARMA": StockMeta("SUNPHARMA", "SUNPHARMA.NS", "Sun Pharmaceutical", "Pharma", 350, 20.0),
    "DRREDDY": StockMeta("DRREDDY", "DRREDDY.NS", "Dr. Reddy's Labs", "Pharma", 625, 20.0),
    "CIPLA": StockMeta("CIPLA", "CIPLA.NS", "Cipla Ltd", "Pharma", 650, 20.0),
    # Metals
    "TATASTEEL": StockMeta("TATASTEEL", "TATASTEEL.NS", "Tata Steel Ltd", "Metals", 5500, 2.5),
    "HINDALCO": StockMeta("HINDALCO", "HINDALCO.NS", "Hindalco Industries", "Metals", 1400, 10.0),
    "JSWSTEEL": StockMeta("JSWSTEEL", "JSWSTEEL.NS", "JSW Steel Ltd", "Metals", 675, 10.0),
    # FMCG & Consumer
    "ITC": StockMeta("ITC", "ITC.NS", "ITC Ltd", "FMCG & Consumer", 1600, 5.0),
    "HINDUNILVR": StockMeta("HINDUNILVR", "HINDUNILVR.NS", "Hindustan Unilever", "FMCG & Consumer", 300, 20.0),
    "TITAN": StockMeta("TITAN", "TITAN.NS", "Titan Company Ltd", "FMCG & Consumer", 175, 50.0),
    # Telecom
    "BHARTIARTL": StockMeta("BHARTIARTL", "BHARTIARTL.NS", "Bharti Airtel Ltd", "Telecom", 475, 20.0),
}

TOP_15_SYMBOLS = [
    "RELIANCE",
    "HDFCBANK",
    "ICICIBANK",
    "INFY",
    "TCS",
    "SBIN",
    "AXISBANK",
    "BHARTIARTL",
    "LT",
    "TATAMOTORS",
    "M&M",
    "SUNPHARMA",
    "ITC",
    "BAJFINANCE",
    "TATASTEEL",
]

CORE_30_SYMBOLS = [sym for sym, m in FNO_UNIVERSE.items() if not m.is_index]
INDEX_SYMBOLS = ["NIFTY", "BANKNIFTY", "FINNIFTY"]

UNIVERSE_PRESETS: dict[str, list[str]] = {
    "Top 15 Liquid F&O": TOP_15_SYMBOLS,
    "Core 30 F&O Stocks": CORE_30_SYMBOLS,
    "Indices Only": INDEX_SYMBOLS,
}


def get_preset_metas(preset: str) -> list[StockMeta]:
    """Return `StockMeta` list for a named preset."""
    symbols = UNIVERSE_PRESETS.get(preset, TOP_15_SYMBOLS)
    return [FNO_UNIVERSE[s] for s in symbols if s in FNO_UNIVERSE]


def _default_meta_for_symbol(symbol: str) -> StockMeta:
    clean = symbol.strip().upper().replace(".NS", "")
    if clean in FNO_UNIVERSE:
        return FNO_UNIVERSE[clean]
    return StockMeta(
        symbol=clean,
        yf_ticker=f"{clean}.NS",
        name=clean,
        sector="Custom",
        lot_size=500,
        strike_step=20.0,
        is_index=False,
    )


def resolve_custom_symbols(raw: str) -> list[StockMeta]:
    """Parse comma-separated NSE symbols into deduplicated `StockMeta` entries."""
    seen: set[str] = set()
    metas: list[StockMeta] = []
    for part in raw.split(","):
        sym = part.strip().upper()
        if not sym:
            continue
        meta = _default_meta_for_symbol(sym)
        if meta.symbol not in seen:
            seen.add(meta.symbol)
            metas.append(meta)
    return metas
